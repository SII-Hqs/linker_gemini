# FSR采集数据回放 v2：基于 frame_log.csv 精确对齐回放
# 支持两种模式：
#   1. 帧模式（默认）：按 frame_log.csv 逐帧回放，显示对齐的压力值
#   2. 压力模式：按 pressure_log.csv 全量回放压力曲线，匹配最近图像帧
import cv2
import numpy as np
import os
import csv
import sys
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

    thresh_y = margin_top + plot_h - int(plot_h * (PRESSURE_THRESHOLD - y_min) / y_range)
    thresh_y = int(np.clip(thresh_y, margin_top, margin_top + plot_h))
    cv2.line(plot, (margin_left, thresh_y), (margin_left + plot_w, thresh_y), (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(plot, f"Thresh:{PRESSURE_THRESHOLD}", (margin_left + plot_w - 130, thresh_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv2.LINE_AA)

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
    color_dir = os.path.join(session_path, 'color')
    depth_npy_dir = os.path.join(session_path, 'depth_npy')
    frame_csv_path = os.path.join(session_path, 'frame_log.csv')
    pressure_csv_path = os.path.join(session_path, 'pressure_log.csv')

    # 加载帧对齐日志
    frame_log = []
    if os.path.exists(frame_csv_path):
        with open(frame_csv_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                frame_log.append({
                    'frame_idx': int(row[0]),
                    'frame_timestamp_ms': int(row[1]),
                    'matched_pressure': int(row[2]),
                    'pressure_timestamp_ms': int(row[3]),
                    'sync_error_ms': float(row[4]),
                })
    else:
        print(f"[Warning] frame_log.csv not found, falling back to pressure_log.csv only")

    # 加载全量压力日志
    pressure_log = []
    if os.path.exists(pressure_csv_path):
        with open(pressure_csv_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                pressure_log.append((int(row[0]), int(row[1])))

    print(f"[Info] Loaded {len(frame_log)} aligned frames, {len(pressure_log)} pressure samples")

    return {
        'frame_log': frame_log,
        'pressure_log': pressure_log,
        'color_dir': color_dir,
        'depth_npy_dir': depth_npy_dir,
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
    base_dir = 'recordings/fsr_capture'
    if len(sys.argv) > 1:
        session_path = sys.argv[1]
    else:
        if not os.path.isdir(base_dir):
            print(f"[Error] Directory not found: {base_dir}")
            return
        sessions = sorted([d for d in os.listdir(base_dir)
                           if os.path.isdir(os.path.join(base_dir, d))])
        if not sessions:
            print(f"[Error] No sessions found in {base_dir}")
            return
        print("Available sessions:")
        for i, s in enumerate(sessions):
            print(f"  [{i}] {s}")
        choice = input(f"Select session [0-{len(sessions)-1}] (default: latest): ").strip()
        idx = len(sessions) - 1 if choice == '' else int(choice)
        session_path = os.path.join(base_dir, sessions[idx])

    print(f"[Info] Loading session: {session_path}")
    session = load_session(session_path)
    if session is None:
        return

    frame_log = session['frame_log']
    pressure_log = session['pressure_log']
    color_dir = session['color_dir']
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

        # 加载图像
        ts_str = str(frame_ts_ms)
        color_path = os.path.join(color_dir, f"{ts_str}.png")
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

        # 叠加信息
        elapsed = (frame_ts_ms - t0) / 1000.0
        info = f"Time: {elapsed:.1f}s / {total_duration_s:.1f}s | " \
               f"Frame: {current_idx}/{total_frames} | " \
               f"Speed: {speed:.1f}x | " \
               f"Pressure: {matched_pressure} | " \
               f"{'PAUSED' if paused else 'PLAYING'}"
        cv2.putText(display, info, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        if sync_error >= 0:
            sync_color = (0, 255, 0) if sync_error < 10 else (0, 165, 255) if sync_error < 30 else (0, 0, 255)
            cv2.putText(display, f"sync: {sync_error:.1f}ms", (display.shape[1] - 160, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, sync_color, 1, cv2.LINE_AA)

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