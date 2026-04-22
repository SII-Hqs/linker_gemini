import argparse
import os
import time

import cv2
import numpy as np
from pyorbbecsdk import *

from utils import frame_to_bgr_image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture synchronized RGB PNG images and depth NPY arrays from an Orbbec/Gemini camera."
    )
    parser.add_argument(
        "-o",
        "--output",
        default="my_data",
        help="Output directory. Default: my_data",
    )
    parser.add_argument(
        "-n",
        "--max-frames",
        type=int,
        default=0,
        help="Number of frames to save. Use 0 for unlimited. Default: 0",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show live RGB and depth preview. Press ESC or q to stop.",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=1000,
        help="Frame wait timeout in milliseconds. Default: 1000",
    )
    return parser.parse_args()


def make_output_dirs(output_dir):
    rgb_dir = os.path.join(output_dir, "rgb")
    depth_dir = os.path.join(output_dir, "depth")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    return rgb_dir, depth_dir


def next_frame_index(rgb_dir, depth_dir):
    existing_indices = []
    for name in os.listdir(rgb_dir):
        stem, ext = os.path.splitext(name)
        if ext.lower() == ".png" and stem.isdigit():
            existing_indices.append(int(stem))
    for name in os.listdir(depth_dir):
        stem, ext = os.path.splitext(name)
        if ext.lower() == ".npy" and stem.isdigit():
            existing_indices.append(int(stem))
    if not existing_indices:
        return 0
    return max(existing_indices) + 1


def depth_frame_to_mm(depth_frame):
    width = depth_frame.get_width()
    height = depth_frame.get_height()
    depth_raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
    depth_raw = depth_raw.reshape((height, width))

    get_depth_scale = getattr(depth_frame, "get_depth_scale", None)
    if get_depth_scale is None:
        return depth_raw.copy()

    depth_scale = float(get_depth_scale())
    if depth_scale == 1.0:
        return depth_raw.copy()

    depth_mm = depth_raw.astype(np.float32) * depth_scale
    depth_mm = np.rint(depth_mm)
    depth_mm = np.clip(depth_mm, 0, np.iinfo(np.uint16).max)
    return depth_mm.astype(np.uint16)


def make_depth_preview(depth_mm):
    valid_mask = depth_mm > 0
    if not np.any(valid_mask):
        return np.zeros((*depth_mm.shape, 3), dtype=np.uint8)

    valid_depth = depth_mm[valid_mask]
    min_depth = np.percentile(valid_depth, 2)
    max_depth = np.percentile(valid_depth, 98)
    if max_depth <= min_depth:
        max_depth = min_depth + 1

    depth_vis = np.clip((depth_mm.astype(np.float32) - min_depth) * 255.0 / (max_depth - min_depth), 0, 255)
    depth_vis = depth_vis.astype(np.uint8)
    depth_vis[~valid_mask] = 0
    return cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)


def setup_camera():
    pipeline = Pipeline()
    config = Config()
    device = pipeline.get_device()

    try:
        device.timer_sync_with_host()
    except OBError as e:
        print(e)

    config.enable_stream(OBSensorType.COLOR_SENSOR)
    config.enable_stream(OBSensorType.DEPTH_SENSOR)
    pipeline.start(config)
    return pipeline


def save_rgb_depth(rgb_dir, depth_dir, index, color_image, depth_mm):
    stem = f"{index:06d}"
    rgb_path = os.path.join(rgb_dir, f"{stem}.png")
    depth_path = os.path.join(depth_dir, f"{stem}.npy")

    if not cv2.imwrite(rgb_path, color_image):
        raise RuntimeError(f"Failed to write RGB image: {rgb_path}")
    np.save(depth_path, depth_mm)


def main():
    args = parse_args()
    rgb_dir, depth_dir = make_output_dirs(args.output)
    frame_index = next_frame_index(rgb_dir, depth_dir)

    pipeline = None
    saved_count = 0
    start_time = time.time()

    print(f"Saving RGB images to:   {rgb_dir}")
    print(f"Saving depth images to: {depth_dir}")
    print("Depth images are saved as .npy arrays in millimeters.")
    print("Press Ctrl+C to stop." if not args.preview else "Press ESC or q to stop.")

    try:
        pipeline = setup_camera()

        while args.max_frames <= 0 or saved_count < args.max_frames:
            frames = pipeline.wait_for_frames(args.timeout_ms)
            if frames is None:
                print("Waiting for frames timed out.")
                continue

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if color_frame is None or depth_frame is None:
                continue

            color_image = frame_to_bgr_image(color_frame)
            if color_image is None:
                print("Failed to convert color frame.")
                continue

            depth_mm = depth_frame_to_mm(depth_frame)
            save_rgb_depth(rgb_dir, depth_dir, frame_index, color_image, depth_mm)

            saved_count += 1
            if saved_count == 1 or saved_count % 30 == 0:
                elapsed = max(time.time() - start_time, 1e-6)
                print(f"Saved {saved_count} frames, latest: {frame_index:06d}, {saved_count / elapsed:.2f} FPS")

            frame_index += 1

            if args.preview:
                depth_preview = make_depth_preview(depth_mm)
                depth_preview = cv2.resize(depth_preview, (color_image.shape[1], color_image.shape[0]))
                display = np.hstack((color_image, depth_preview))
                cv2.imshow("RGB | Depth", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        if pipeline is not None:
            pipeline.stop()
        cv2.destroyAllWindows()

    print(f"Done. Saved {saved_count} RGB/depth pairs to: {args.output}")


if __name__ == "__main__":
    main()
