# ******************************************************************************
#  Copyright (c) 2024 Orbbec 3D Technology, Inc
#  ... (保留原始许可声明)
# ******************************************************************************

import argparse
import os
import threading

import cv2
import numpy as np
from pyorbbecsdk import *
from utils import frame_to_bgr_image


class GlobalState:
    def __init__(self):
        self.frame_mutex = threading.Lock()
        self.recorder = None
        self.is_recording = False
        self.recording_completed = False
        self.stop_rendering = False
        self.cached_frames = {
            "color": None,
        }
        self.output_bag_path = None


state = GlobalState()


def setup_camera():
    """
    初始化相机管道，仅启用彩色流。
    返回 pipeline 和 device，不立即创建录制器。
    """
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
    return pipeline, device


def process_color(frame):
    """处理彩色帧为 BGR 图像。"""
    if frame is None:
        return state.cached_frames["color"]
    return frame_to_bgr_image(frame)


def video_frame_callback(frames):
    """视频帧回调：仅处理彩色帧。"""
    if frames is None:
        return

    with state.frame_mutex:
        color_frame = frames.get_color_frame()
        if color_frame:
            state.cached_frames["color"] = process_color(color_frame)


def create_display(blocks, width=1280, height=720):
    """居中显示单张彩色图像。"""
    if not blocks:
        return np.zeros((height, width, 3), dtype=np.uint8)

    img = blocks[0]
    h_orig, w_orig = img.shape[:2]
    scale = min(width / w_orig, height / h_orig)
    nw, nh = int(w_orig * scale), int(h_orig * scale)
    resized = cv2.resize(img, (nw, nh))

    display = np.zeros((height, width, 3), dtype=np.uint8)
    dx = (width - nw) // 2
    dy = (height - nh) // 2
    display[dy : dy + nh, dx : dx + nw] = resized
    return display


def render_and_record(device):
    """
    渲染主循环。
    按 S 键：未录制时开始录制；录制中则停止录制并退出预览。
    按 Q/ESC 键：直接退出；若正在录制则先停止并标记可转换。
    """
    window_name = "Color Stream Viewer (S: start/stop recording, Q/ESC: quit)"
    display_width = 1280
    display_height = 720

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, display_width, display_height)

    while not state.stop_rendering:
        with state.frame_mutex:
            color_img = state.cached_frames.get("color")

        if color_img is None:
            key = cv2.waitKey(5) & 0xFF
            if key in (ord("q"), 27):
                state.stop_rendering = True
                break
            continue

        display = create_display([color_img], display_width, display_height)
        cv2.imshow(window_name, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            if not state.is_recording:
                try:
                    state.recorder = RecordDevice(device, state.output_bag_path)
                    state.is_recording = True
                    print(f"[RECORDING STARTED] Saving to {state.output_bag_path}")
                    print("Press S again to stop recording, then convert to MP4.")
                except Exception as e:
                    print(f"[ERROR] Failed to start recording: {e}")
            else:
                stop_recording()
                state.stop_rendering = True
                break
        elif key in (ord("q"), 27):
            if state.is_recording:
                print("[INFO] Recording stopped due to quit.")
                stop_recording()
            state.stop_rendering = True
            break


def stop_recording():
    """释放录制器，关闭 .bag 文件。"""
    if state.recorder is not None:
        state.recorder = None
    state.is_recording = False
    state.recording_completed = True
    print("[RECORDING STOPPED]")


def convert_bag_to_mp4(bag_path, mp4_path, fps=30):
    """
    将 .bag 文件中的彩色流转换为 .mp4 视频文件。
    """
    if not os.path.isfile(bag_path):
        print(f"[ERROR] File not found: {bag_path}")
        return False

    playback = PlaybackDevice(bag_path)
    pipeline = Pipeline(playback)
    config = Config()
    device = pipeline.get_device()

    sensor_list = device.get_sensor_list()
    color_enabled = False
    for i in range(len(sensor_list)):
        try:
            sensor_type = sensor_list[i].get_type()
            if sensor_type == OBSensorType.COLOR_SENSOR:
                config.enable_stream(sensor_type)
                color_enabled = True
                break
        except Exception:
            continue

    if not color_enabled:
        print("[ERROR] No color sensor found in the .bag file.")
        return False

    playback_stopped = [False]

    def on_status_change(status):
        if status == OBPlaybackStatus.STOPPED:
            playback_stopped[0] = True

    playback.set_playback_status_change_callback(on_status_change)
    pipeline.start(config)

    writer = None
    frame_count = 0

    print(f"[INFO] Converting: {bag_path} -> {mp4_path}")
    try:
        while not playback_stopped[0]:
            frames = pipeline.wait_for_frames(1000)
            if frames is None:
                continue

            color_frame = frames.get_color_frame()
            if color_frame is None:
                continue

            bgr_image = frame_to_bgr_image(color_frame)
            if bgr_image is None:
                continue

            if writer is None:
                h, w = bgr_image.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(mp4_path, fourcc, fps, (w, h))
                if not writer.isOpened():
                    print(f"[ERROR] Failed to open VideoWriter for {mp4_path}")
                    return False

            writer.write(bgr_image)
            frame_count += 1

            if frame_count % 100 == 0:
                print(f"  [INFO] {frame_count} frames written...")

    except Exception as e:
        print(f"[ERROR] {e}")
        return False
    finally:
        pipeline.stop()
        if writer is not None:
            writer.release()

    print(f"[DONE] {frame_count} frames written to {mp4_path}")
    return frame_count > 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Record Orbbec RGB stream to .bag, then convert it to .mp4."
    )
    parser.add_argument(
        "bag_path",
        nargs="?",
        help="Output .bag file path. If omitted, the script will prompt for it.",
    )
    parser.add_argument(
        "mp4_path",
        nargs="?",
        help="Output .mp4 file path. Defaults to the same basename as bag_path.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30,
        help="FPS used when writing the MP4 file. Default: 30.",
    )
    return parser.parse_args()


def normalize_paths(bag_path, mp4_path):
    if not bag_path:
        bag_path = input(
            "Enter output filename (.bag) and press Enter to start camera preview: "
        ).strip()

    if not bag_path:
        return None, None

    root, ext = os.path.splitext(bag_path)
    if ext.lower() != ".bag":
        bag_path = f"{bag_path}.bag"
        root = bag_path[:-4]

    if not mp4_path:
        mp4_path = f"{root}.mp4"

    return bag_path, mp4_path


def main():
    args = parse_args()
    bag_path, mp4_path = normalize_paths(args.bag_path, args.mp4_path)
    if not bag_path:
        print("No filename provided. Exiting.")
        return

    state.output_bag_path = bag_path
    pipeline = None

    try:
        pipeline, device = setup_camera()
        render_and_record(device)
    except Exception as e:
        print(f"[ERROR] {str(e)}")
    finally:
        if state.recorder:
            state.recorder = None
        if pipeline is not None:
            pipeline.stop()
        cv2.destroyAllWindows()

    if state.recording_completed:
        convert_bag_to_mp4(bag_path, mp4_path, args.fps)
    else:
        print("[INFO] No recording completed. MP4 conversion skipped.")

    print("Program exited.")


if __name__ == "__main__":
    main()
