#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
from pyorbbecsdk import *

def get_camera_intrinsics_and_distortion():
    """
    获取 Orbbec 相机的彩色和深度内参及畸变参数
    返回两个字典: color_params, depth_params
    """
    pipeline = Pipeline()

    try:
        # 1. 获取彩色传感器配置
        color_sensor = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        if color_sensor is None:
            raise RuntimeError("未找到彩色传感器")
        color_profile = color_sensor.get_default_video_stream_profile()
        if color_profile is None:
            raise RuntimeError("未找到默认彩色视频流配置")

        # 2. 获取深度传感器配置
        depth_sensor = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        if depth_sensor is None:
            raise RuntimeError("未找到深度传感器")
        depth_profile = depth_sensor.get_default_video_stream_profile()
        if depth_profile is None:
            raise RuntimeError("未找到默认深度视频流配置")

        # 3. 提取内参 (Intrinsic)
        color_intrin = color_profile.get_intrinsic()
        depth_intrin = depth_profile.get_intrinsic()

        # 4. 提取畸变参数 (Distortion)
        color_dist = color_profile.get_distortion()
        depth_dist = depth_profile.get_distortion()

        # 5. 组装成便于保存的字典
        color_params = {
            "width": color_intrin.width,
            "height": color_intrin.height,
            "fx": color_intrin.fx,
            "fy": color_intrin.fy,
            "cx": color_intrin.cx,
            "cy": color_intrin.cy,
            "distortion": {
                "k1": color_dist.k1,
                "k2": color_dist.k2,
                "p1": color_dist.p1,
                "p2": color_dist.p2,
                "k3": color_dist.k3,
                "k4": color_dist.k4,
                "k5": color_dist.k5,
                "k6": color_dist.k6,
            }
        }

        depth_params = {
            "width": depth_intrin.width,
            "height": depth_intrin.height,
            "fx": depth_intrin.fx,
            "fy": depth_intrin.fy,
            "cx": depth_intrin.cx,
            "cy": depth_intrin.cy,
            "distortion": {
                "k1": depth_dist.k1,
                "k2": depth_dist.k2,
                "p1": depth_dist.p1,
                "p2": depth_dist.p2,
                "k3": depth_dist.k3,
                "k4": depth_dist.k4,
                "k5": depth_dist.k5,
                "k6": depth_dist.k6,
            }
        }

        return color_params, depth_params

    finally:
        # 确保 pipeline 停止（即使出错）
        pipeline.stop()

def save_params_to_json(color_params, depth_params, output_dir="."):
    """将彩色和深度参数保存为 JSON 文件"""
    os.makedirs(output_dir, exist_ok=True)

    color_path = os.path.join(output_dir, "color_intrinsics.json")
    depth_path = os.path.join(output_dir, "depth_intrinsics.json")

    with open(color_path, "w") as f:
        json.dump(color_params, f, indent=4)
    print(f"彩色相机参数已保存到: {color_path}")

    with open(depth_path, "w") as f:
        json.dump(depth_params, f, indent=4)
    print(f"深度相机参数已保存到: {depth_path}")

def main():
    print("正在连接 Orbbec 相机并读取内参...")
    try:
        color_params, depth_params = get_camera_intrinsics_and_distortion()

        print("\n===== 彩色相机内参 =====")
        print(f"分辨率: {color_params['width']} x {color_params['height']}")
        print(f"fx = {color_params['fx']:.6f}, fy = {color_params['fy']:.6f}")
        print(f"cx = {color_params['cx']:.6f}, cy = {color_params['cy']:.6f}")
        print("畸变参数:", color_params["distortion"])

        print("\n===== 深度相机内参 =====")
        print(f"分辨率: {depth_params['width']} x {depth_params['height']}")
        print(f"fx = {depth_params['fx']:.6f}, fy = {depth_params['fy']:.6f}")
        print(f"cx = {depth_params['cx']:.6f}, cy = {depth_params['cy']:.6f}")
        print("畸变参数:", depth_params["distortion"])

        # 保存到当前目录下的 camera_params 文件夹
        save_params_to_json(color_params, depth_params, output_dir="camera_params")

    except Exception as e:
        print(f"发生错误: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())