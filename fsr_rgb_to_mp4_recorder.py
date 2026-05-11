# FSR + RGB recorder:
#   1. Press S to start/stop saving.
#   2. Read FSR pressure data from /dev/ttyUSB0 @ 115200.
#   3. Preview RGB camera on top and pressure curve below.
#   4. Align pressure samples to RGB frames by monotonic timestamps.
#   5. Save pressure CSV, RGB images, frame alignment CSV, and MP4 from RGB images.

import argparse
import csv
import json
import os
import threading
import time
from collections import deque

import cv2
import numpy as np
import serial
from pyorbbecsdk import *
from utils import frame_to_bgr_image


DEFAULT_COM_PORT = "/dev/ttyUSB0"
DEFAULT_BAUD_RATE = 115200
DEFAULT_SAVE_ROOT = "recordings/fsr_rgb_capture"
PRESSURE_PLOT_POINTS = 500
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720


class GlobalState:
    def __init__(self):
        self.frame_mutex = threading.Lock()
        self.pressure_mutex = threading.Lock()
        self.stop_flag = False
        self.recording = False
        self.recording_completed = False

        self.current_pressure = 0
        self.current_pressure_ts = 0.0
        self.pressure_history = deque(maxlen=PRESSURE_PLOT_POINTS)
        self.pressure_log_buffer = deque()

        self.cached_color = None
        self.frame_monotonic_ts = 0.0
        self.frame_new = False

        self.epoch_offset = time.time() - time.monotonic()


state = GlobalState()


def monotonic_to_epoch_ms(mono_ts):
    return int((mono_ts + state.epoch_offset) * 1000)


def setup_camera():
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
        print(f"[ERROR] Failed to enable color stream: {e}")
        raise

    pipeline.start(config, video_frame_callback)
    return pipeline


def video_frame_callback(frames):
    if frames is None:
        return

    color_frame = frames.get_color_frame()
    if color_frame is None:
        return

    color_img = frame_to_bgr_image(color_frame)
    if color_img is None:
        return

    with state.frame_mutex:
        state.cached_color = color_img
        state.frame_monotonic_ts = time.monotonic()
        state.frame_new = True


def serial_read_thread(port, baud_rate):
    try:
        ser = serial.Serial(port, baud_rate, timeout=0.1)
        print(f"[Serial] Opened {port} @ {baud_rate}")
    except serial.SerialException as e:
        print(f"[Serial] Error: {e}")
        state.stop_flag = True
        return

    buffer = bytearray()

    while not state.stop_flag:
        try:
            if ser.in_waiting <= 0:
                time.sleep(0.005)
                continue

            data = ser.read(ser.in_waiting)
            buffer.extend(data)

            while len(buffer) >= 6:
                if buffer[0] != 0x40 or buffer[1] != 0x5C:
                    del buffer[0:1]
                    continue

                packet = buffer[:6]
                checksum = sum(packet[:5]) & 0xFF
                if checksum != packet[5]:
                    del buffer[0:1]
                    continue

                pressure = (packet[2] << 16) | (packet[3] << 8) | packet[4]
                ts = time.monotonic()

                with state.pressure_mutex:
                    state.current_pressure = pressure
                    state.current_pressure_ts = ts
                    state.pressure_history.append((ts, pressure))
                    if state.recording:
                        state.pressure_log_buffer.append((ts, pressure))

                del buffer[:6]

        except Exception as e:
            print(f"[Serial] Read error: {e}")
            break

    ser.close()
    print("[Serial] Closed.")


def find_nearest_pressure(pressure_history, target_ts):
    if not pressure_history:
        return 0, 0.0, float("inf")

    best_ts, best_p = pressure_history[0]
    best_dt = abs(best_ts - target_ts)

    for ts, pressure in pressure_history[1:]:
        dt = abs(ts - target_ts)
        if dt < best_dt:
            best_ts = ts
            best_p = pressure
            best_dt = dt

    return best_p, best_ts, best_dt


def draw_pressure_plot(pressure_history, current_pressure, recording, width=1280, height=240):
    plot = np.zeros((height, width, 3), dtype=np.uint8)
    margin_left, margin_right, margin_top, margin_bottom = 70, 20, 35, 35
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    cv2.rectangle(
        plot,
        (margin_left, margin_top),
        (margin_left + plot_w, margin_top + plot_h),
        (35, 35, 35),
        -1,
    )

    data = [p for _, p in pressure_history]
    if not data:
        cv2.putText(
            plot,
            "Waiting for FSR data...",
            (margin_left + 10, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )
        return plot

    y_min = 0
    y_max = max(max(data), 1000)
    y_range = max(y_max - y_min, 1)

    for i in range(6):
        y_val = y_min + y_range * i / 5
        y_px = margin_top + plot_h - int(plot_h * i / 5)
        cv2.line(plot, (margin_left, y_px), (margin_left + plot_w, y_px), (60, 60, 60), 1)
        cv2.putText(
            plot,
            f"{int(y_val)}",
            (8, y_px + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

    points = []
    for i, val in enumerate(data):
        x = margin_left + int(plot_w * i / max(len(data) - 1, 1))
        y = margin_top + plot_h - int(plot_h * (val - y_min) / y_range)
        points.append((x, int(np.clip(y, margin_top, margin_top + plot_h))))

    if len(points) >= 2:
        cv2.polylines(plot, [np.array(points, dtype=np.int32)], False, (0, 220, 120), 2, cv2.LINE_AA)

    status = "REC" if recording else "Standby"
    status_color = (0, 0, 255) if recording else (0, 220, 120)
    cv2.putText(
        plot,
        "FSR Pressure",
        (margin_left, margin_top - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        plot,
        f"P={current_pressure} | {status}",
        (margin_left + plot_w - 210, margin_top - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        status_color,
        1,
        cv2.LINE_AA,
    )
    return plot


def resize_to_fit(image, width, height):
    display = np.zeros((height, width, 3), dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (nw, nh))
    dx = (width - nw) // 2
    dy = (height - nh) // 2
    display[dy : dy + nh, dx : dx + nw] = resized
    return display


def make_preview(color_img, pressure_history, pressure, recording, frame_count):
    camera_h = int(DISPLAY_HEIGHT * 0.67)
    plot_h = DISPLAY_HEIGHT - camera_h

    if color_img is None:
        top = np.zeros((camera_h, DISPLAY_WIDTH, 3), dtype=np.uint8)
        cv2.putText(
            top,
            "Waiting for RGB frames...",
            (30, camera_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )
    else:
        top = resize_to_fit(color_img, DISPLAY_WIDTH, camera_h)

    status_text = "REC" if recording else "Standby"
    status_color = (0, 0, 255) if recording else (0, 220, 120)
    cv2.putText(top, status_text, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_color, 2, cv2.LINE_AA)
    cv2.putText(
        top,
        f"Frames: {frame_count} | S: start/stop | Q/ESC: quit",
        (18, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )

    plot = draw_pressure_plot(pressure_history, pressure, recording, DISPLAY_WIDTH, plot_h)
    return np.vstack([top, plot])


def flush_pressure_log(pressure_writer):
    with state.pressure_mutex:
        pending = list(state.pressure_log_buffer)
        state.pressure_log_buffer.clear()

    for mono_ts, pressure in pending:
        pressure_writer.writerow([monotonic_to_epoch_ms(mono_ts), f"{mono_ts:.6f}", pressure])


def write_metadata(path, args, session_name, started_epoch_ms=None, stopped_epoch_ms=None, frame_count=0):
    metadata = {
        "session_name": session_name,
        "port": args.port,
        "baud_rate": args.baud,
        "fps": args.fps,
        "started_epoch_ms": started_epoch_ms,
        "stopped_epoch_ms": stopped_epoch_ms,
        "frame_count": frame_count,
        "pressure_plot_points": PRESSURE_PLOT_POINTS,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def images_to_mp4(frame_rows, session_dir, mp4_path, fps):
    if not frame_rows:
        print("[INFO] No RGB frames saved. MP4 creation skipped.")
        return False

    first_path = os.path.join(session_dir, frame_rows[0]["image_path"])
    first_img = cv2.imread(first_path)
    if first_img is None:
        print(f"[ERROR] Failed to read first image: {first_path}")
        return False

    h, w = first_img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(mp4_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        print(f"[ERROR] Failed to open VideoWriter for {mp4_path}")
        return False

    written = 0
    try:
        for row in frame_rows:
            image_path = os.path.join(session_dir, row["image_path"])
            img = cv2.imread(image_path)
            if img is None:
                print(f"[WARN] Skipping unreadable image: {image_path}")
                continue
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            writer.write(img)
            written += 1
    finally:
        writer.release()

    print(f"[DONE] {written} frames written to {mp4_path}")
    return written > 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Record FSR pressure + RGB images, align them, then create MP4."
    )
    parser.add_argument("--port", default=DEFAULT_COM_PORT, help=f"Serial port. Default: {DEFAULT_COM_PORT}")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE, help=f"Baud rate. Default: {DEFAULT_BAUD_RATE}")
    parser.add_argument("--save-root", default=DEFAULT_SAVE_ROOT, help=f"Save root. Default: {DEFAULT_SAVE_ROOT}")
    parser.add_argument("--fps", type=float, default=30.0, help="MP4 FPS. Default: 30")
    return parser.parse_args()


def main():
    args = parse_args()
    session_name = time.strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(args.save_root, session_name)
    rgb_dir = os.path.join(session_dir, "rgb")
    os.makedirs(rgb_dir, exist_ok=True)

    pressure_csv_path = os.path.join(session_dir, "pressure_log.csv")
    frame_csv_path = os.path.join(session_dir, "frame_log.csv")
    metadata_path = os.path.join(session_dir, "metadata.json")
    mp4_path = os.path.join(session_dir, "session.mp4")

    print(f"[Info] Save directory: {session_dir}")
    print("[Info] Press S to start/stop saving. Press Q or ESC to quit.")

    pressure_csv = open(pressure_csv_path, "w", newline="")
    frame_csv = open(frame_csv_path, "w", newline="")
    pressure_writer = csv.writer(pressure_csv)
    frame_writer = csv.writer(frame_csv)
    pressure_writer.writerow(["timestamp_ms", "monotonic_ts", "pressure"])
    frame_writer.writerow(
        [
            "frame_idx",
            "image_path",
            "frame_timestamp_ms",
            "frame_monotonic_ts",
            "matched_pressure",
            "pressure_timestamp_ms",
            "pressure_monotonic_ts",
            "sync_error_ms",
        ]
    )

    write_metadata(metadata_path, args, session_name)

    serial_thread = threading.Thread(target=serial_read_thread, args=(args.port, args.baud), daemon=True)
    serial_thread.start()

    pipeline = None
    frame_count = 0
    frame_rows = []
    started_epoch_ms = None
    stopped_epoch_ms = None

    try:
        pipeline = setup_camera()
        window_name = "FSR RGB Recorder (S: start/stop, Q/ESC: quit)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)

        while not state.stop_flag:
            flush_pressure_log(pressure_writer)

            with state.pressure_mutex:
                pressure = state.current_pressure
                pressure_hist = list(state.pressure_history)
                recording = state.recording

            with state.frame_mutex:
                color_img = state.cached_color
                frame_ts = state.frame_monotonic_ts
                is_new_frame = state.frame_new
                state.frame_new = False
                if color_img is not None:
                    color_img = color_img.copy()

            if recording and is_new_frame and color_img is not None:
                frame_epoch_ms = monotonic_to_epoch_ms(frame_ts)
                filename = f"{frame_count:06d}_{frame_epoch_ms}.png"
                rel_image_path = os.path.join("rgb", filename)
                abs_image_path = os.path.join(session_dir, rel_image_path)

                cv2.imwrite(abs_image_path, color_img)

                matched_p, matched_ts, sync_dt = find_nearest_pressure(pressure_hist, frame_ts)
                pressure_epoch_ms = monotonic_to_epoch_ms(matched_ts) if sync_dt != float("inf") else -1
                sync_error_ms = round(sync_dt * 1000, 3) if sync_dt != float("inf") else -1

                row = {
                    "frame_idx": frame_count,
                    "image_path": rel_image_path,
                    "frame_timestamp_ms": frame_epoch_ms,
                    "frame_monotonic_ts": f"{frame_ts:.6f}",
                    "matched_pressure": matched_p,
                    "pressure_timestamp_ms": pressure_epoch_ms,
                    "pressure_monotonic_ts": f"{matched_ts:.6f}" if sync_dt != float("inf") else "",
                    "sync_error_ms": sync_error_ms,
                }
                frame_writer.writerow(
                    [
                        row["frame_idx"],
                        row["image_path"],
                        row["frame_timestamp_ms"],
                        row["frame_monotonic_ts"],
                        row["matched_pressure"],
                        row["pressure_timestamp_ms"],
                        row["pressure_monotonic_ts"],
                        row["sync_error_ms"],
                    ]
                )
                frame_rows.append(row)
                frame_count += 1

            preview = make_preview(color_img, pressure_hist, pressure, recording, frame_count)
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                with state.pressure_mutex:
                    state.recording = not state.recording
                    recording = state.recording
                if recording:
                    started_epoch_ms = int(time.time() * 1000)
                    print("[RECORDING STARTED]")
                else:
                    stopped_epoch_ms = int(time.time() * 1000)
                    state.recording_completed = True
                    print("[RECORDING STOPPED]")
                    break
            elif key in (ord("q"), 27):
                with state.pressure_mutex:
                    was_recording = state.recording
                    state.recording = False
                if was_recording:
                    stopped_epoch_ms = int(time.time() * 1000)
                    state.recording_completed = True
                    print("[RECORDING STOPPED]")
                break

    except KeyboardInterrupt:
        if state.recording:
            stopped_epoch_ms = int(time.time() * 1000)
            state.recording_completed = True
        state.recording = False
    except Exception as e:
        print(f"[ERROR] {e}")
    finally:
        flush_pressure_log(pressure_writer)
        state.stop_flag = True
        if pipeline is not None:
            pipeline.stop()
        cv2.destroyAllWindows()
        pressure_csv.close()
        frame_csv.close()
        serial_thread.join(timeout=2.0)
        write_metadata(metadata_path, args, session_name, started_epoch_ms, stopped_epoch_ms, frame_count)

    if state.recording_completed:
        images_to_mp4(frame_rows, session_dir, mp4_path, args.fps)
    else:
        print("[INFO] No recording completed. MP4 creation skipped.")

    print(f"[Done] RGB frames: {rgb_dir}")
    print(f"[Done] Pressure log: {pressure_csv_path}")
    print(f"[Done] Frame alignment log: {frame_csv_path}")
    print(f"[Done] Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
