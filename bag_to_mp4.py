# ******************************************************************************
#  Copyright (c) 2024 Orbbec 3D Technology, Inc
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
# ******************************************************************************

import sys
import os
import cv2
import numpy as np
from pyorbbecsdk import *
from utils import frame_to_bgr_image


def convert_bag_to_mp4(bag_path, mp4_path, fps=30):
    """
    将 .bag 文件中的彩色流转换为 .mp4 视频文件。
    """
    if not os.path.isfile(bag_path):
        print(f"[ERROR] File not found: {bag_path}")
        return

    playback = PlaybackDevice(bag_path)
    pipeline = Pipeline(playback)
    config = Config()
    device = pipeline.get_device()

    # 启用彩色传感器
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
        return

    # 用于检测回放结束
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
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(mp4_path, fourcc, fps, (w, h))
                if not writer.isOpened():
                    print(f"[ERROR] Failed to open VideoWriter for {mp4_path}")
                    return

            writer.write(bgr_image)
            frame_count += 1

            if frame_count % 100 == 0:
                print(f"  [INFO] {frame_count} frames written...")

    except Exception as e:
        print(f"[ERROR] {e}")
    finally:
        pipeline.stop()
        if writer is not None:
            writer.release()
        print(f"[DONE] {frame_count} frames written to {mp4_path}")


def main():
    if len(sys.argv) >= 2:
        bag_path = sys.argv[1]
    else:
        bag_path = input("Enter input .bag file path: ").strip()

    if not bag_path:
        print("No input file provided. Exiting.")
        return

    if len(sys.argv) >= 3:
        mp4_path = sys.argv[2]
    else:
        mp4_path = os.path.splitext(bag_path)[0] + ".mp4"

    convert_bag_to_mp4(bag_path, mp4_path)


if __name__ == "__main__":
    main()
