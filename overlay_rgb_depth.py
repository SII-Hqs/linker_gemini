import argparse
import os
import sys

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize a depth .npy file as a colormap overlay on an RGB image."
    )
    parser.add_argument("rgb", nargs="?", help="Path to RGB image, for example my_data/rgb/000000.png")
    parser.add_argument("depth", nargs="?", help="Path to depth .npy file, for example my_data/depth/000000.npy")
    parser.add_argument(
        "-o",
        "--output",
        help="Output path for the overlay image. Default: save next to RGB image as *_overlay.png.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="Depth overlay opacity from 0.0 to 1.0. Default: 0.45",
    )
    parser.add_argument(
        "--min-depth",
        type=float,
        default=None,
        help="Minimum depth in mm for visualization. Default: 2nd percentile of valid depth.",
    )
    parser.add_argument(
        "--max-depth",
        type=float,
        default=None,
        help="Maximum depth in mm for visualization. Default: 98th percentile of valid depth.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Do not open a preview window. Useful when combined with --output.",
    )
    return parser.parse_args()


def choose_file(title, filetypes):
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise RuntimeError("tkinter is not available; pass file paths on the command line.") from exc

    root = tk.Tk()
    root.withdraw()
    root.update()
    path = filedialog.askopenfilename(title=title, filetypes=filetypes)
    root.destroy()
    return path


def infer_depth_path(rgb_path):
    rgb_dir = os.path.dirname(rgb_path)
    session_dir = os.path.dirname(rgb_dir)
    stem = os.path.splitext(os.path.basename(rgb_path))[0]

    candidates = [
        os.path.join(session_dir, "depth", f"{stem}.npy"),
        os.path.join(session_dir, "depth_npy", f"{stem}.npy"),
        os.path.join(rgb_dir, f"{stem}.npy"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def default_output_path(rgb_path):
    rgb_dir = os.path.dirname(rgb_path)
    stem = os.path.splitext(os.path.basename(rgb_path))[0]
    return os.path.join(rgb_dir, f"{stem}_overlay.png")


def load_inputs(rgb_path, depth_path):
    color_image = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if color_image is None:
        raise RuntimeError(f"Failed to read RGB image: {rgb_path}")

    depth_mm = np.load(depth_path)
    if depth_mm.ndim != 2:
        raise RuntimeError(f"Depth array must be 2D, got shape {depth_mm.shape}: {depth_path}")

    if depth_mm.shape[:2] != color_image.shape[:2]:
        depth_mm = cv2.resize(
            depth_mm,
            (color_image.shape[1], color_image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        print("Depth size did not match RGB size; resized depth for visualization only.")

    return color_image, depth_mm


def depth_to_colormap(depth_mm, min_depth=None, max_depth=None):
    valid_mask = depth_mm > 0
    if not np.any(valid_mask):
        return np.zeros((*depth_mm.shape, 3), dtype=np.uint8), valid_mask

    valid_depth = depth_mm[valid_mask].astype(np.float32)
    if min_depth is None:
        min_depth = float(np.percentile(valid_depth, 2))
    if max_depth is None:
        max_depth = float(np.percentile(valid_depth, 98))
    if max_depth <= min_depth:
        max_depth = min_depth + 1.0

    depth_vis = np.clip((depth_mm.astype(np.float32) - min_depth) * 255.0 / (max_depth - min_depth), 0, 255)
    depth_vis = depth_vis.astype(np.uint8)
    depth_vis[~valid_mask] = 0

    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    depth_color[~valid_mask] = 0
    return depth_color, valid_mask


def make_overlay(color_image, depth_mm, alpha, min_depth=None, max_depth=None):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    depth_color, valid_mask = depth_to_colormap(depth_mm, min_depth, max_depth)

    overlay = color_image.copy()
    blended = cv2.addWeighted(color_image, 1.0 - alpha, depth_color, alpha, 0)
    overlay[valid_mask] = blended[valid_mask]
    return overlay, depth_color


def show_preview(color_image, depth_color, overlay, alpha):
    target_height = 540
    scale = target_height / overlay.shape[0]
    target_size = (int(overlay.shape[1] * scale), target_height)

    color_display = cv2.resize(color_image, target_size)
    depth_display = cv2.resize(depth_color, target_size)
    overlay_display = cv2.resize(overlay, target_size)
    display = np.hstack((color_display, depth_display, overlay_display))

    cv2.putText(display, "RGB", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(display, "Depth", (target_size[0] + 12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(display, f"Overlay alpha={alpha:.2f}", (target_size[0] * 2 + 12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.namedWindow("RGB | Depth | Overlay", cv2.WINDOW_NORMAL)
    cv2.imshow("RGB | Depth | Overlay", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    args = parse_args()

    rgb_path = args.rgb
    if not rgb_path:
        rgb_path = choose_file(
            "Choose RGB image",
            [("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")],
        )
    if not rgb_path:
        print("No RGB image selected.")
        return 1

    depth_path = args.depth or infer_depth_path(rgb_path)
    if not depth_path:
        depth_path = choose_file("Choose depth .npy file", [("NumPy files", "*.npy"), ("All files", "*.*")])
    if not depth_path:
        print("No depth file selected.")
        return 1

    color_image, depth_mm = load_inputs(rgb_path, depth_path)
    overlay, depth_color = make_overlay(
        color_image,
        depth_mm,
        alpha=args.alpha,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )

    print(f"RGB:   {rgb_path}")
    print(f"Depth: {depth_path}")
    print(f"Shape: RGB {color_image.shape[1]}x{color_image.shape[0]}, depth {depth_mm.shape[1]}x{depth_mm.shape[0]}")

    output_path = args.output or default_output_path(rgb_path)
    if not cv2.imwrite(output_path, overlay):
        raise RuntimeError(f"Failed to write overlay image: {output_path}")
    print(f"Saved overlay: {output_path}")

    if not args.no_preview:
        show_preview(color_image, depth_color, overlay, args.alpha)

    return 0


if __name__ == "__main__":
    sys.exit(main())
