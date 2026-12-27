"""读取 OAK-D-S2 的 CAM_A 输出帧，打印有效内参并保存为 JSON。"""

import json
from datetime import timedelta
from pathlib import Path

import depthai as dai


# 与 rgb_depth_align.py 的 CAM_A 输出模式一致。
CAMERA_SOCKET = dai.CameraBoardSocket.CAM_A
RGB_SIZE = (896, 512)
FPS = 25.0
RESIZE_MODE = dai.ImgResizeMode.CROP
UNDISTORTED = True
OUTPUT_PATH = Path(__file__).resolve().with_name("cam_a_intrinsics_896x512.json")


def main():
    if not dai.Device.getAllAvailableDevices():
        raise SystemExit("DepthAI 未发现可用的 OAK 设备。")

    with dai.Pipeline() as pipeline:
        camera = pipeline.create(dai.node.Camera).build(CAMERA_SOCKET)
        output = camera.requestOutput(
            RGB_SIZE, resizeMode=RESIZE_MODE, fps=FPS, enableUndistortion=UNDISTORTED
        )
        queue = output.createOutputQueue(maxSize=1, blocking=False)
        pipeline.start()

        frame = queue.get(timedelta(seconds=10))
        if frame is None:
            raise SystemExit("等待 CAM_A 输出帧超时。")

        width, height = frame.getWidth(), frame.getHeight()
        if (width, height) != RGB_SIZE:
            raise SystemExit(f"CAM_A 实际输出 {width} × {height}，预期为 {RGB_SIZE[0]} × {RGB_SIZE[1]}。")
        transform = frame.getTransformation()
        if not transform.isValid():
            raise SystemExit("CAM_A 输出帧没有可用的内参元数据。")

        intrinsics = transform.getIntrinsicMatrix()
        calibration = {
            "camera_socket": CAMERA_SOCKET.name,
            "width": width,
            "height": height,
            "fps": FPS,
            "resize_mode": RESIZE_MODE.name,
            "undistorted": UNDISTORTED,
            "intrinsics_unit": "pixels",
            "K": intrinsics,
        }
        OUTPUT_PATH.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")

        print(f"CAM_A output: {width} x {height}")
        print("K (CAM_A output, pixels):")
        for row in intrinsics:
            print("  [" + ", ".join(f"{value:.6f}" for value in row) + "]")
        print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
