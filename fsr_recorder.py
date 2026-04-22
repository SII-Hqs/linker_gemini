# FSR触发式相机采集 v2：严格时间戳同步
# 改进：
#   1. 压力数据带独立高精度时间戳，存入带时间戳的环形缓冲区
#   2. 图像仅在新帧到来时保存（去重），不重复写入同一帧
#   3. 保存时对每帧做最近邻压力匹配，写入 frame_log.csv 实现精确对齐
#   4. 压力序列独立记录到 pressure_log.csv（全量、高频）
import cv2
import numpy as np
from pyorbbecsdk import *
from utils import frame_to_bgr_image
import threading
import serial
import time
import os
import csv
from collections import deque

# ================= 配置参数 =================
COM_PORT = '/dev/ttyUSB0'
BAUD_RATE = 115200
PRESSURE_THRESHOLD = 500
SAVE_DIR = 'recordings/fsr_capture'
PRESSURE_PLOT_POINTS = 500
# ============================================


class GlobalState:
    def __init__(self):
        self.frame_mutex = threading.Lock()
        self.pressure_mutex = threading.Lock()
        self.stop_flag = False
        self.recording = False

        # 压力：带时间戳的环形缓冲区
        self.current_pressure = 0
        self.current_pressure_ts = 0.0  # time.monotonic()
        self.pressure_history = deque(maxlen=PRESSURE_PLOT_POINTS)  # (monotonic_ts, pressure)
        self.pressure_log_buffer = deque()  # 待写入CSV的压力记录

        # 相机帧：新帧标记
        self.cached_frames = {
            'color': None,
            'depth_raw': None,
        }
        self.frame_monotonic_ts = 0.0  # 帧到达的 monotonic 时间
        self.frame_new = False  # 标记是否有未消费的新帧

        # monotonic -> epoch 偏移量（启动时计算一次）
        self.epoch_offset = time.time() - time.monotonic()


state = GlobalState()


def monotonic_to_epoch_ms(mono_ts):
    """将 monotonic 时间戳转换为 epoch 毫秒"""
    return int((mono_ts + state.epoch_offset) * 1000)


def setup_camera():
    """初始化相机，启用彩色流和深度流"""
    pipeline = Pipeline()
    config = Config()
    device = pipeline.get_device()
    try:
        device.timer_sync_with_host()
    except OBError as e:
        print(e)

    try:
        config.enable_stream(OBSensorType.COLOR_SENSOR)
    except Exception as e:
        print(f"Failed to enable color stream: {e}")
        raise
    try:
        config.enable_stream(OBSensorType.DEPTH_SENSOR)
    except Exception as e:
        print(f"Failed to enable depth stream: {e}")
        raise

    pipeline.start(config, video_frame_callback)
    return pipeline


def video_frame_callback(frames):
    """视频帧回调：缓存彩色帧和深度帧，打上 monotonic 时间戳"""
    if frames is None:
        return
    with state.frame_mutex:
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if color_frame:
            state.cached_frames['color'] = frame_to_bgr_image(color_frame)

        if depth_frame:
            try:
                depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                depth_data = depth_data.reshape(depth_frame.get_height(), depth_frame.get_width())
                state.cached_frames['depth_raw'] = depth_data.copy()
            except ValueError:
                pass

        state.frame_monotonic_ts = time.monotonic()
        state.frame_new = True


def serial_read_thread():
    """串口线程：持续读取FSR压力数据，每个采样带独立 monotonic 时间戳"""
    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=0.1)
        print(f"[Serial] Opened {COM_PORT} @ {BAUD_RATE}")
    except serial.SerialException as e:
        print(f"[Serial] Error: {e}")
        state.stop_flag = True
        return

    buffer = bytearray()

    while not state.stop_flag:
        try:
            if ser.in_waiting > 0:
                data = ser.read(ser.in_waiting)
                buffer.extend(data)

                while len(buffer) >= 6:
                    if buffer[0] == 0x40 and buffer[1] == 0x5C:
                        packet = buffer[:6]
                        checksum = sum(packet[:5]) & 0xFF
                        if checksum == packet[5]:
                            pressure = (packet[2] << 16) | (packet[3] << 8) | packet[4]
                            ts = time.monotonic()
                            with state.pressure_mutex:
                                state.current_pressure = pressure
                                state.current_pressure_ts = ts
                                state.pressure_history.append((ts, pressure))
                                state.pressure_log_buffer.append((ts, pressure))
                                if not state.recording and pressure > PRESSURE_THRESHOLD:
                                    state.recording = True
                                    print(f"[Trigger] Pressure {pressure} > {PRESSURE_THRESHOLD}, recording started!")
                            del buffer[:6]
                        else:
                            del buffer[0:1]
                    else:
                        del buffer[0:1]
            else:
                time.sleep(0.005)
        except Exception as e:
            print(f"[Serial] Read error: {e}")
            break

    ser.close()
    print("[Serial] Closed.")


def find_nearest_pressure(pressure_history, target_ts):
    """在压力历史中找到最接近 target_ts 的采样值和时间差"""
    if not pressure_history:
        return 0, float('inf')
    best_p = 0
    best_dt = float('inf')
    for ts, p in pressure_history:
        dt = abs(ts - target_ts)
        if dt < best_dt:
            best_dt = dt
            best_p = p
    return best_p, best_dt


def depth_to_colormap(depth_raw):
    """将原始深度数据转换为伪彩色可视化图像"""
    if depth_raw is None:
        return None
    depth_vis = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)


def draw_pressure_plot(pressure_history, current_pressure, recording, width=640, height=360):
    """用OpenCV绘制实时压力曲线图"""
    plot = np.zeros((height, width, 3), dtype=np.uint8)
    margin_left, margin_right, margin_top, margin_bottom = 60, 20, 40, 40
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    cv2.rectangle(plot, (margin_left, margin_top),
                  (margin_left + plot_w, margin_top + plot_h), (40, 40, 40), -1)

    data = [p for _, p in pressure_history]
    if not data:
        cv2.putText(plot, "Waiting for sensor data...", (margin_left + 10, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 1, cv2.LINE_AA)
        return plot

    y_min = 0
    y_max = max(max(data), PRESSURE_THRESHOLD * 2, 1000)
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

    n = len(data)
    points = []
    for i, val in enumerate(data):
        x = margin_left + int(plot_w * i / max(n - 1, 1))
        y = margin_top + plot_h - int(plot_h * (val - y_min) / y_range)
        y = int(np.clip(y, margin_top, margin_top + plot_h))
        points.append((x, y))

    if len(points) >= 2:
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(plot, [pts], False, (0, 255, 0), 1, cv2.LINE_AA)

    title = "Pressure Curve"
    cv2.putText(plot, title, (margin_left, margin_top - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    status_text = f"P={current_pressure}"
    status_color = (0, 255, 0)
    if recording:
        status_text += " | REC"
        status_color = (0, 0, 255)
    else:
        status_text += " | Standby"
    cv2.putText(plot, status_text, (margin_left + plot_w - 160, margin_top - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1, cv2.LINE_AA)

    return plot


def main():
    session_name = time.strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(SAVE_DIR, session_name)
    os.makedirs(save_path, exist_ok=True)
    color_dir = os.path.join(save_path, 'color')
    depth_npy_dir = os.path.join(save_path, 'depth_npy')
    depth_png_dir = os.path.join(save_path, 'depth_png')
    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(depth_npy_dir, exist_ok=True)
    os.makedirs(depth_png_dir, exist_ok=True)

    # 压力全量日志（高频，独立时间戳）
    pressure_csv_path = os.path.join(save_path, 'pressure_log.csv')
    pressure_csv = open(pressure_csv_path, 'w', newline='')
    pressure_writer = csv.writer(pressure_csv)
    pressure_writer.writerow(['timestamp_ms', 'pressure'])

    # 帧级对齐日志（每帧一行，含匹配的压力值和时间差）
    frame_csv_path = os.path.join(save_path, 'frame_log.csv')
    frame_csv = open(frame_csv_path, 'w', newline='')
    frame_writer = csv.writer(frame_csv)
    frame_writer.writerow(['frame_idx', 'frame_timestamp_ms', 'matched_pressure',
                           'pressure_timestamp_ms', 'sync_error_ms'])

    print(f"[Info] Save directory: {save_path}")
    print(f"[Info] Pressure threshold: {PRESSURE_THRESHOLD}")
    print(f"[Info] Waiting for pressure spike > {PRESSURE_THRESHOLD} to start recording...")
    print(f"[Info] Press 'q' or ESC to quit.")

    serial_thread = threading.Thread(target=serial_read_thread, daemon=True)
    serial_thread.start()

    try:
        pipeline = setup_camera()
    except Exception as e:
        print(f"[Error] Camera setup failed: {e}")
        state.stop_flag = True
        pressure_csv.close()
        frame_csv.close()
        return

    WINDOW_NAME = "FSR Triggered Capture v2 (q to quit)"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    frame_count = 0

    try:
        while not state.stop_flag:
            # 1) 刷写压力缓冲区到CSV（高频独立记录）
            with state.pressure_mutex:
                pressure = state.current_pressure
                recording = state.recording
                pressure_hist = list(state.pressure_history)
                # 批量取出待写入的压力记录
                pending_pressure = list(state.pressure_log_buffer)
                state.pressure_log_buffer.clear()

            for mono_ts, p in pending_pressure:
                pressure_writer.writerow([monotonic_to_epoch_ms(mono_ts), p])

            # 2) 取帧（仅处理新帧）
            with state.frame_mutex:
                color_img = state.cached_frames['color']
                depth_raw = state.cached_frames['depth_raw']
                frame_ts = state.frame_monotonic_ts
                is_new_frame = state.frame_new
                state.frame_new = False

            # 3) 仅在录制中 + 新帧到来时保存
            if recording and is_new_frame and color_img is not None and depth_raw is not None:
                frame_epoch_ms = monotonic_to_epoch_ms(frame_ts)
                ts_str = str(frame_epoch_ms)

                cv2.imwrite(os.path.join(color_dir, f"{ts_str}.png"), color_img)
                np.save(os.path.join(depth_npy_dir, f"{ts_str}.npy"), depth_raw)
                depth_vis = depth_to_colormap(depth_raw)
                if depth_vis is not None:
                    cv2.imwrite(os.path.join(depth_png_dir, f"{ts_str}.png"), depth_vis)

                # 最近邻匹配压力值
                matched_p, sync_dt = find_nearest_pressure(pressure_hist, frame_ts)
                matched_p_epoch_ms = monotonic_to_epoch_ms(frame_ts + (sync_dt if sync_dt != float('inf') else 0))
                sync_error_ms = round(sync_dt * 1000, 2) if sync_dt != float('inf') else -1

                frame_writer.writerow([frame_count, frame_epoch_ms, matched_p,
                                       matched_p_epoch_ms, sync_error_ms])
                frame_count += 1

            # 4) 预览
            top_parts = []
            if color_img is not None:
                top_parts.append(color_img)
            depth_vis_display = depth_to_colormap(depth_raw) if depth_raw is not None else None
            if depth_vis_display is not None:
                top_parts.append(depth_vis_display)

            if top_parts:
                target_h = 360
                resized = []
                for img in top_parts:
                    scale = target_h / img.shape[0]
                    resized.append(cv2.resize(img, (int(img.shape[1] * scale), target_h)))
                top_row = np.hstack(resized)
                top_w = top_row.shape[1]

                plot_h = 360
                pressure_plot = draw_pressure_plot(pressure_hist, pressure, recording,
                                                   width=top_w, height=plot_h)
                display = np.vstack([top_row, pressure_plot])

                if recording:
                    cv2.putText(display, ">>> RECORDING <<<", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.putText(display, f"Frames saved: {frame_count}", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA)
                else:
                    cv2.putText(display, f"Standby - waiting for pressure > {PRESSURE_THRESHOLD}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

                cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break

    except KeyboardInterrupt:
        pass

    # 清理：刷写剩余压力数据
    with state.pressure_mutex:
        remaining = list(state.pressure_log_buffer)
        state.pressure_log_buffer.clear()
    for mono_ts, p in remaining:
        pressure_writer.writerow([monotonic_to_epoch_ms(mono_ts), p])

    state.stop_flag = True
    pipeline.stop()
    cv2.destroyAllWindows()
    pressure_csv.close()
    frame_csv.close()
    serial_thread.join(timeout=2.0)
    print(f"\n[Done] Saved {frame_count} frames to: {save_path}")
    print(f"[Done] Pressure log: {pressure_csv_path}")
    print(f"[Done] Frame alignment log: {frame_csv_path}")


if __name__ == "__main__":
    main()
