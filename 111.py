import depthai as dai
import numpy as np

calib = dai.CalibrationHandler(
    "OAK_D_S2_before_calibration.json"
)

np.set_printoptions(precision=6, suppress=True)

# RGB相机
socket = dai.CameraBoardSocket.CAM_A

# 获取1280×960内参
K_1280 = np.array(
    calib.getCameraIntrinsics(socket, 1280, 960)
)

# 获取640×480内参
K_640 = np.array(
    calib.getCameraIntrinsics(socket, 640, 480)
)

print("1280×960 RGB内参：")
print(K_1280)

print("\n640×480 RGB内参：")
print(K_640)

print("\nRGB畸变系数：")
print(calib.getDistortionCoefficients(socket))