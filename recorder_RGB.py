# ******************************************************************************
#  Copyright (c) 2024 Orbbec 3D Technology, Inc
#  ... (保留原始许可声明)
# ******************************************************************************

import cv2
import numpy as np
from pyorbbecsdk import *
from utils import frame_to_bgr_image
import threading

class GlobalState:
    def __init__(self):
        self.frame_mutex = threading.Lock()
        self.recorder = None
        self.is_recording = False          # 是否正在录制
        self.stop_rendering = False
        self.cached_frames = {
            'color': None,
        }
        self.output_filename = None        # 保存用户指定的输出文件名

state = GlobalState()

def setup_camera():
    """
    初始化相机管道，仅启用彩色流。
    返回 pipeline 和 device，不创建录制器。
    """
    pipeline = Pipeline()
    config = Config()
    device = pipeline.get_device()
    try:
        device.timer_sync_with_host()
    except OBError as e:
        print(e)

    # 仅启用彩色传感器
    try:
        config.enable_stream(OBSensorType.COLOR_SENSOR)
    except Exception as e:
        print(f"Failed to enable color stream: {e}")
        raise

    pipeline.start(config, video_frame_callback)
    return pipeline, device

def setup_imu():
    """本需求不需要 IMU"""
    return None

def process_color(frame):
    """处理彩色帧为 BGR 图像"""
    if frame is None:
        return state.cached_frames['color']
    return frame_to_bgr_image(frame)

def video_frame_callback(frames):
    """视频帧回调：仅处理彩色帧"""
    if frames is None:
        return
    with state.frame_mutex:
        color_frame = frames.get_color_frame()
        if color_frame:
            state.cached_frames['color'] = process_color(color_frame)

def imu_frame_callback(imu_frames):
    pass

def create_display(blocks, width=1280, height=720):
    """居中显示单张彩色图像"""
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
    display[dy:dy+nh, dx:dx+nw] = resized
    return display

def render_frames(device):
    """
    渲染主循环。
    按 S 键：未录制时开始录制（使用预定的文件名）；录制中则停止录制并退出。
    按 Q/ESC 键：直接退出（若正在录制则先停止）。
    """
    WINDOW_NAME = "Color Stream Viewer (Press S to start/stop recording)"
    DISPLAY_WIDTH = 1280
    DISPLAY_HEIGHT = 720

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    while not state.stop_rendering:
        with state.frame_mutex:
            color_img = state.cached_frames.get('color')
        if color_img is None:
            if cv2.waitKey(5) & 0xFF in [ord('q'), 27]:
                break
            continue

        display = create_display([color_img], DISPLAY_WIDTH, DISPLAY_HEIGHT)
        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            if not state.is_recording:
                # 开始录制：使用预先指定的文件名创建录制器
                if not state.output_filename:
                    print("[ERROR] No output filename specified.")
                    continue
                try:
                    state.recorder = RecordDevice(device, state.output_filename)
                    state.is_recording = True
                    print(f"[RECORDING STARTED] Saving to {state.output_filename}")
                    print("Press S again to stop recording and exit.")
                except Exception as e:
                    print(f"Failed to start recording: {e}")
            else:
                # 停止录制并退出
                print("[RECORDING STOPPED]")
                if state.recorder:
                    state.recorder = None   # 释放录制器，自动关闭文件
                state.stop_rendering = True
                break
        elif key in (ord('q'), 27):  # q 或 ESC 直接退出
            if state.is_recording:
                print("[Recording stopped due to quit]")
                state.recorder = None
            state.stop_rendering = True
            break

def main():
    # 第一步：要求用户输入输出文件名
    file_path = input("Enter output filename (.bag) and press Enter to start camera preview: ").strip()
    if not file_path:
        print("No filename provided. Exiting.")
        return
    state.output_filename = file_path

    try:
        # 第二步：初始化摄像头（仅预览，不录制）
        pipeline, device = setup_camera()

        # 第三步：进入渲染预览循环
        render_frames(device)

    except Exception as e:
        print(f"Error: {str(e)}")
    finally:
        # 清理资源
        if state.recorder:
            state.recorder = None
        pipeline.stop()
        cv2.destroyAllWindows()
        print("Program exited.")

if __name__ == "__main__":
    main()