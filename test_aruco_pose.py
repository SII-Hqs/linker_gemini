import cv2
import cv2.aruco as aruco
import numpy as np
import json
from pyorbbecsdk import *
from utils import frame_to_bgr_image

# ========== 1. 读取内参 ==========
with open("camera_params/color_intrinsics.json", "r") as f:
    data = json.load(f)

fx = data["fx"]
fy = data["fy"]
cx = data["cx"]
cy = data["cy"]

dist_dict = data["distortion"]

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
], dtype=np.float32)

dist = np.array([
    dist_dict["k1"],
    dist_dict["k2"],
    dist_dict["p1"],
    dist_dict["p2"],
    dist_dict["k3"]
], dtype=np.float32)

# ========== 2. marker 实际边长 ==========
marker_length = 0.04   # 4 cm = 0.04 m

# ========== 3. ArUco 字典 ==========
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
parameters = aruco.DetectorParameters()

detector = aruco.ArucoDetector(aruco_dict, parameters)

# ========== 4. 打开 Gemini / Orbbec 彩色流 ==========
pipeline = Pipeline()
config = Config()

try:
    config.enable_stream(OBSensorType.COLOR_SENSOR)
    pipeline.start(config)
    print("相机已启动，按 ESC 退出")

    while True:
        frames = pipeline.wait_for_frames(100)
        if frames is None:
            continue

        color_frame = frames.get_color_frame()
        if color_frame is None:
            print("未获取到彩色图像")
            continue

        frame = frame_to_bgr_image(color_frame)
        if frame is None:
            print("彩色图像格式转换失败")
            continue

        corners, ids, rejected = detector.detectMarkers(frame)

        if ids is not None and len(ids) > 0:
            aruco.drawDetectedMarkers(frame, corners, ids)

            # 单 marker pose
            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                corners, marker_length, K, dist
            )

            for i in range(len(ids)):
                cv2.drawFrameAxes(frame, K, dist, rvecs[i], tvecs[i], 0.03)

                marker_id = int(ids[i][0])
                tx, ty, tz = tvecs[i][0]
                text = f"id={marker_id} t=({tx:.3f},{ty:.3f},{tz:.3f})m"
                cv2.putText(frame, text, (20, 40 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow("aruco pose test", frame)
        key = cv2.waitKey(1)
        if key == 27:   # ESC 退出
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
