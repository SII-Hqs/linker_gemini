# FSR采集数据回放 v2：基于 frame_log.csv 精确对齐回放
# 支持两种模式：
#   1. 帧模式（默认）：按 frame_log.csv 逐帧回放，显示对齐的压力值
#   2. 压力模式：按 pressure_log.csv 全量回放压力曲线，匹配最近图像帧
import cv2
import numpy as np
import os
import csv
import sys
import json
from collections import deque

# ================= 配置参数 =================
PRESSURE_THRESHOLD = 500
PRESSURE_PLOT_POINTS = 500
# ============================================


def depth_to_colormap(depth_raw):
    """将原始深度数据转换为伪彩色可视化图像"""
    if depth_raw is None:
        return None
    depth_vis = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)


def draw_pressure_plot(all_pressures, current_idx, sync_error_ms=None, width=640, height=360):
    """用OpenCV绘制压力曲线，高亮当前回放位置"""
    plot = np.zeros((height, width, 3), dtype=np.uint8)
    margin_left, margin_right, margin_top, margin_bottom = 60, 20, 40, 40
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    cv2.rectangle(plot, (margin_left, margin_top),
                  (margin_left + plot_w, margin_top + plot_h), (40, 40, 40), -1)

    if not all_pressures:
        return plot

    window_start = max(0, current_idx - PRESSURE_PLOT_POINTS + 1)
    window_data = all_pressures[window_start:current_idx + 1]

    if not window_data:
        return plot

    y_min = 0
    y_max = max(max(window_data), PRESSURE_THRESHOLD * 2, 1000)
    y_range = y_max - y_min if y_max > y_min else 1

    num_grid = 5
    for i in range(num_grid + 1):
        y_val = y_min + y_range * i / num_grid
        y_px = margin_top + plot_h - int(plot_h * i / num_grid)
        cv2.line(plot, (margin_left, y_px), (margin_left + plot_w, y_px), (60, 60, 60), 1)
        cv2.putText(plot, f"{int(y_val)}", (5, y_px + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1, cv2.LINE_AA)

    n = len(window_data)
    points = []
    for i, val in enumerate(window_data):
        x = margin_left + int(plot_w * i / max(n - 1, 1))
        y = margin_top + plot_h - int(plot_h * (val - y_min) / y_range)
        y = int(np.clip(y, margin_top, margin_top + plot_h))
        points.append((x, y))

    if len(points) >= 2:
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(plot, [pts], False, (0, 255, 0), 1, cv2.LINE_AA)

    if points:
        cx, cy = points[-1]
        cv2.circle(plot, (cx, cy), 5, (0, 255, 255), -1)

    current_pressure = window_data[-1]
    cv2.putText(plot, "Pressure Curve (Playback)", (margin_left, margin_top - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    info = f"P={current_pressure}"
    if sync_error_ms is not None and sync_error_ms >= 0:
        info += f" | sync_err={sync_error_ms:.1f}ms"
    cv2.putText(plot, info, (margin_left + plot_w - 250, margin_top - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

    return plot


def load_session(session_path):
    """加载采集session数据"""
    old_color_dir = os.path.join(session_path, 'color')
    new_rgb_dir = os.path.join(session_path, 'rgb')
    color_dir = new_rgb_dir if os.path.isdir(new_rgb_dir) else old_color_dir
    depth_npy_dir = os.path.join(session_path, 'depth_npy')
    frame_csv_path = os.path.join(session_path, 'frame_log.csv')
    pressure_csv_path = os.path.join(session_path, 'pressure_log.csv')
    metadata_path = os.path.join(session_path, 'metadata.json')

    metadata = {}
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        except Exception as e:
            print(f"[Warning] Failed to read metadata.json: {e}")

    # 加载帧对齐日志
    frame_log = []
    if os.path.exists(frame_csv_path):
        with open(frame_csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    if 'image_path' in row:
                        frame_log.append({
                            'frame_idx': int(row['frame_idx']),
                            'image_path': row['image_path'],
                            'frame_timestamp_ms': int(row['frame_timestamp_ms']),
                            'matched_pressure': int(row['matched_pressure']),
                            'pressure_timestamp_ms': int(row['pressure_timestamp_ms']),
                            'sync_error_ms': float(row['sync_error_ms']),
                        })
                    else:
                        frame_ts_ms = int(row['frame_timestamp_ms'])
                        frame_log.append({
                            'frame_idx': int(row['frame_idx']),
                            'image_path': os.path.join('color', f"{frame_ts_ms}.png"),
                            'frame_timestamp_ms': frame_ts_ms,
                            'matched_pressure': int(row['matched_pressure']),
                            'pressure_timestamp_ms': int(row['pressure_timestamp_ms']),
                            'sync_error_ms': float(row['sync_error_ms']),
                        })
                except (KeyError, ValueError) as e:
                    print(f"[Warning] Skipping bad frame_log row: {row} ({e})")
    else:
        print(f"[Warning] frame_log.csv not found, falling back to pressure_log.csv only")

    # 加载全量压力日志
    pressure_log = []
    if os.path.exists(pressure_csv_path):
        with open(pressure_csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    timestamp_ms = int(row['timestamp_ms'])
                    if 'pressure' in row:
                        pressure = int(row['pressure'])
                    else:
                        # 兼容极早期两列格式：timestamp_ms,pressure
                        values = list(row.values())
                        pressure = int(values[1])
                    pressure_log.append((timestamp_ms, pressure))
                except (KeyError, ValueError, IndexError) as e:
                    print(f"[Warning] Skipping bad pressure_log row: {row} ({e})")

    print(f"[Info] Loaded {len(frame_log)} aligned frames, {len(pressure_log)} pressure samples")

    return {
        'frame_log': frame_log,
        'pressure_log': pressure_log,
        'color_dir': color_dir,
        'depth_npy_dir': depth_npy_dir,
        'session_path': session_path,
        'metadata': metadata,
    }


def find_pressure_index(pressure_log, target_ts_ms):
    """二分查找 pressure_log 中最接近 target_ts_ms 的索引"""
    if not pressure_log:
        return 0
    lo, hi = 0, len(pressure_log) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if pressure_log[mid][0] < target_ts_ms:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0 and abs(pressure_log[lo - 1][0] - target_ts_ms) < abs(pressure_log[lo][0] - target_ts_ms):
        return lo - 1
    return lo


def main():
    base_dir = 'recordings/fsr_rgb_capture'
    if len(sys.argv) > 1:
        session_path = sys.argv[1]
    else:
        search_dirs = [base_dir, 'recordings/fsr_capture']
        sessions = []
        for root in search_dirs:
            if not os.path.isdir(root):
                continue
            sessions.extend([
                os.path.join(root, d)
                for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d))
            ])
        if not sessions:
            print(f"[Error] No sessions found in: {', '.join(search_dirs)}")
            return
        sessions = sorted(sessions)
        print("Available sessions:")
        for i, s in enumerate(sessions):
            print(f"  [{i}] {s}")
        choice = input(f"Select session [0-{len(sessions)-1}] (default: latest): ").strip()
        idx = len(sessions) - 1 if choice == '' else int(choice)
        session_path = sessions[idx]

    print(f"[Info] Loading session: {session_path}")
    session = load_session(session_path)
    if session is None:
        return

    frame_log = session['frame_log']
    pressure_log = session['pressure_log']
    session_path = session['session_path']
    depth_npy_dir = session['depth_npy_dir']
    all_pressures = [p for _, p in pressure_log]

    if not frame_log:
        print("[Error] No frame data to replay.")
        return

    total_frames = len(frame_log)
    t0 = frame_log[0]['frame_timestamp_ms']
    t_end = frame_log[-1]['frame_timestamp_ms']
    total_duration_s = (t_end - t0) / 1000.0
    print(f"[Info] {total_frames} frames, duration: {total_duration_s:.1f}s")
    print(f"[Info] Controls: SPACE=pause/resume, LEFT/RIGHT=step, +/-=speed, q/ESC=quit")

    WINDOW_NAME = "FSR Playback v2 (SPACE:pause, +/-:speed, q:quit)"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    paused = False
    speed = 1.0
    current_idx = 0

    while current_idx < total_frames:
        entry = frame_log[current_idx]
        frame_ts_ms = entry['frame_timestamp_ms']
        matched_pressure = entry['matched_pressure']
        sync_error = entry['sync_error_ms']

        # 加载图像。新版数据直接记录 image_path，旧版数据由时间戳推导。
        image_path = entry.get('image_path')
        if image_path:
            color_path = os.path.join(session_path, image_path)
            if not os.path.exists(color_path) and image_path.startswith('color' + os.sep):
                color_path = os.path.join(session_path, 'rgb', os.path.basename(image_path))
        else:
            color_path = os.path.join(session_path, 'rgb', f"{frame_ts_ms}.png")
            if not os.path.exists(color_path):
                color_path = os.path.join(session_path, 'color', f"{frame_ts_ms}.png")

        ts_str = str(frame_ts_ms)
        depth_path = os.path.join(depth_npy_dir, f"{ts_str}.npy")

        color_img = cv2.imread(color_path) if os.path.exists(color_path) else None
        depth_raw = np.load(depth_path) if os.path.exists(depth_path) else None

        # 在全量压力序列中定位当前位置
        p_idx = find_pressure_index(pressure_log, frame_ts_ms)

        # === 构建显示 ===
        top_parts = []
        if color_img is not None:
            top_parts.append(color_img)
        depth_vis = depth_to_colormap(depth_raw)
        if depth_vis is not None:
            top_parts.append(depth_vis)

        if top_parts:
            target_h = 360
            resized = []
            for img in top_parts:
                scale = target_h / img.shape[0]
                resized.append(cv2.resize(img, (int(img.shape[1] * scale), target_h)))
            top_row = np.hstack(resized)
            top_w = top_row.shape[1]

            plot_h = 360
            pressure_plot = draw_pressure_plot(all_pressures, p_idx, sync_error,
                                               width=top_w, height=plot_h)
            display = np.vstack([top_row, pressure_plot])
        else:
            display = draw_pressure_plot(all_pressures, p_idx, sync_error, width=1280, height=720)

        cv2.imshow(WINDOW_NAME, display)

        # 帧间延时
        if current_idx + 1 < total_frames and not paused:
            dt_ms = frame_log[current_idx + 1]['frame_timestamp_ms'] - frame_ts_ms
            wait_ms = max(1, int(dt_ms / speed))
        else:
            wait_ms = 30

        key = cv2.waitKey(wait_ms) & 0xFF

        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            paused = not paused
        elif key == ord('+') or key == ord('='):
            speed = min(speed * 2.0, 32.0)
            print(f"[Speed] {speed:.1f}x")
        elif key == ord('-') or key == ord('_'):
            speed = max(speed / 2.0, 0.125)
            print(f"[Speed] {speed:.1f}x")
        elif key == 81 or key == ord('a'):
            current_idx = max(0, current_idx - 10)
            continue
        elif key == 83 or key == ord('d'):
            current_idx = min(total_frames - 1, current_idx + 10)
            continue

        if not paused:
            current_idx += 1

    cv2.destroyAllWindows()
    print("[Done] Playback finished.")


if __name__ == "__main__":
    main()
