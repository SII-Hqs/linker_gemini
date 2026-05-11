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
        default=True,
        help="Show live RGB and depth preview. Enabled by default.",
    )
    parser.add_argument(
        "--no-preview",
        dest="preview",
        action="store_false",
        help="Disable preview window and save continuously.",
    )
    parser.add_argument(
        "--save-on-start",
        action="store_true",
        help="Start saving immediately instead of waiting for the S key.",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=1000,
        help="Frame wait timeout in milliseconds. Default: 1000",
    )
    parser.add_argument(
        "--no-align",
        action="store_true",
        help="Save raw depth instead of aligning depth pixels to the RGB image.",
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


def resize_to_height(image, target_height):
    scale = target_height / image.shape[0]
    target_width = int(image.shape[1] * scale)
    return cv2.resize(image, (target_width, target_height))


def make_preview_display(color_image, depth_mm, saving_enabled, saved_count, frame_index):
    depth_preview = make_depth_preview(depth_mm)
    depth_preview = cv2.resize(depth_preview, (color_image.shape[1], color_image.shape[0]))

    target_height = 480
    color_display = resize_to_height(color_image, target_height)
    depth_display = resize_to_height(depth_preview, target_height)
    display = np.hstack((color_display, depth_display))

    status_color = (0, 0, 255) if saving_enabled else (0, 200, 0)
    status_text = "SAVING" if saving_enabled else "PAUSED"
    help_text = "S: start/pause save   Q/ESC: quit"
    count_text = f"Saved: {saved_count}   Next: {frame_index:06d}"

    cv2.rectangle(display, (0, 0), (display.shape[1], 82), (0, 0, 0), -1)
    cv2.putText(display, f"RGB | Depth    {status_text}", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)
    cv2.putText(display, count_text, (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(display, help_text, (display.shape[1] - 365, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return display


def setup_camera(enable_align):
    pipeline = Pipeline()
    config = Config()
    device = pipeline.get_device()

    try:
        device.timer_sync_with_host()
    except Exception as e:
        print(e)

    color_profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    color_profile = color_profile_list.get_default_video_stream_profile()
    config.enable_stream(color_profile)

    depth_profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    depth_profile = depth_profile_list.get_default_video_stream_profile()
    config.enable_stream(depth_profile)
    config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)

    try:
        pipeline.enable_frame_sync()
    except Exception as e:
        print(e)

    pipeline.start(config)

    align_filter = None
    if enable_align:
        align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)

    return pipeline, align_filter


def align_frames_to_color(frames, align_filter):
    if align_filter is None:
        return frames

    aligned_frames = align_filter.process(frames)
    if aligned_frames is None:
        return None

    return aligned_frames.as_frame_set()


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
    saving_enabled = args.save_on_start
    save_run_start_time = None
    save_run_start_count = 0
    window_name = "RGB | Depth Capture"
    layout_reported = False

    print(f"Saving RGB images to:   {rgb_dir}")
    print(f"Saving depth images to: {depth_dir}")
    print("Depth images are saved as .npy arrays in millimeters.")
    if args.no_align:
        print("Depth alignment is OFF. RGB and depth pixels may not match.")
    else:
        print("Depth alignment is ON. Depth is transformed to RGB pixel coordinates.")
    if args.preview:
        print("Preview controls: S=start/pause saving, Q/ESC=quit.")
        print("Saving is ON at startup." if saving_enabled else "Saving is PAUSED at startup. Press S to start.")
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    else:
        print("Preview disabled. Saving is PAUSED at startup. Use --save-on-start to save without keyboard controls.")

    try:
        pipeline, align_filter = setup_camera(enable_align=not args.no_align)

        while args.max_frames <= 0 or saved_count < args.max_frames:
            frames = pipeline.wait_for_frames(args.timeout_ms)
            if frames is None:
                print("Waiting for frames timed out.")
                continue

            frames = align_frames_to_color(frames, align_filter)
            if frames is None:
                print("Failed to align frames.")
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
            color_shape = color_image.shape[:2]
            depth_shape = depth_mm.shape[:2]
            if not layout_reported:
                print(f"RGB size: {color_shape[1]}x{color_shape[0]}, depth size: {depth_shape[1]}x{depth_shape[0]}")
                layout_reported = True

            if not args.no_align and depth_shape != color_shape:
                print("Aligned depth size does not match RGB size; skipping this frame.")
                continue

            if saving_enabled:
                if save_run_start_time is None:
                    save_run_start_time = time.time()
                    save_run_start_count = saved_count

                save_rgb_depth(rgb_dir, depth_dir, frame_index, color_image, depth_mm)

                saved_count += 1
                if saved_count == 1 or saved_count % 30 == 0:
                    elapsed = max(time.time() - save_run_start_time, 1e-6)
                    saved_this_run = saved_count - save_run_start_count
                    print(f"Saved {saved_count} frames, latest: {frame_index:06d}, {saved_this_run / elapsed:.2f} FPS")

                frame_index += 1

            if args.preview:
                display = make_preview_display(color_image, depth_mm, saving_enabled, saved_count, frame_index)
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("s"):
                    saving_enabled = not saving_enabled
                    if saving_enabled:
                        save_run_start_time = None
                        save_run_start_count = saved_count
                    status = "started" if saving_enabled else "paused"
                    print(f"Saving {status}.")

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        if pipeline is not None:
            pipeline.stop()
        cv2.destroyAllWindows()

    print(f"Done. Saved {saved_count} RGB/depth pairs to: {args.output}")


if __name__ == "__main__":
    main()
