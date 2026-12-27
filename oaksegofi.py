#!/usr/bin/env python3
#  & 'E:\OAK-demo\.oakseg-venv\Scripts\python.exe' 'E:\OAK-demo\oaksegofi.py'
"""用 OAK-D 采集 RGB，在电脑端运行 Road Segmentation ADAS。按 Q 或 Esc 退出。"""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import depthai as dai
import numpy as np


NN_SIZE = (896, 512)
OUTPUT_LAYER = "L0317_ReWeight_SoftMax"
CLASS_COLORS = np.array(
    [[0, 0, 0], [0, 255, 0], [255, 0, 0], [0, 0, 255]],
    dtype=np.uint8,
)  # BGR，依次为背景、道路、路缘、标线。
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = (
    PROJECT_ROOT / "models" / "road-segmentation-adas-0001"
    / "FP16" / "road-segmentation-adas-0001.xml"
)
WINDOW_NAME = "OAK Road Segmentation (Host CPU)"


def create_inference_request(model_path):
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(model_path))
    width, height = NN_SIZE
    if (tuple(model.input(0).shape) != (1, 3, height, width) or
            tuple(model.output(OUTPUT_LAYER).shape) != (1, len(CLASS_COLORS), height, width)):
        raise ValueError("模型输入或输出尺寸与 Road Segmentation ADAS 不匹配。")

    # OpenCV 提供 HWC、uint8 BGR。由 OpenVINO 转换布局和类型，保留 0–255 像素值。
    preprocess = ov.preprocess.PrePostProcessor(model)
    preprocess.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC"))
    preprocess.input().model().set_layout(ov.Layout("NCHW"))
    preprocess.input().preprocess().convert_element_type()
    compiled = core.compile_model(preprocess.build(), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    return compiled.create_infer_request()

# #掩码上色（叠加图）
# def render_prediction(frame, scores, fps, inference_ms):
#     labels = np.argmax(scores, axis=0)
#     colors = CLASS_COLORS[labels]
#     preview = cv2.addWeighted(frame, 1.0, colors, 0.2, 0)
#     cv2.putText(preview, f"FPS {fps:.1f}  |  CPU {inference_ms:.1f} ms", (12, 28),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.7,
#                 (255, 255, 255), 2, cv2.LINE_AA)
#     return preview
def render_prediction(frame, scores, fps, inference_ms):
    labels = np.argmax(scores, axis=0)
    road = (labels == 1)                       # 只保留道路类
    colors = CLASS_COLORS[labels] * road[..., None]   # 其余类别颜色清零 → 加性叠加时不起作用
    preview = cv2.addWeighted(frame, 0.8, colors, 0.2, 0)
    cv2.putText(preview, f"FPS {fps:.1f}  |  CPU {inference_ms:.1f} ms", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return preview



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Intel 官方模型的 .xml 路径，同目录需要对应的 .bin")
    args = parser.parse_args(argv)
    if dai.__version__.split(".", 1)[0] != "3":
        parser.error(f"需要 DepthAI v3，当前版本为 {dai.__version__}")
    model_path = args.model.expanduser()
    if not (model_path.is_file() and model_path.with_suffix(".bin").is_file()):
        parser.error(f"找不到模型文件 {model_path} 或对应的 .bin")
    if not dai.Device.getAllAvailableDevices():
        parser.exit(1, "DepthAI 未发现可用的 OAK，请检查相机连接或占用状态。\n")

    request = create_inference_request(model_path)
    with dai.Pipeline() as pipeline:
        camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        camera_out = camera.requestOutput(NN_SIZE, type=dai.ImgFrame.Type.BGR888p)
        queue = camera_out.createOutputQueue(maxSize=1, blocking=False)

        pipeline.start()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        displayed = 0
        fps = 0.0
        last_report = perf_counter()
        try:
            while pipeline.isRunning():
                message = queue.tryGet()
                if message is not None:
                    frame = message.getCvFrame()
                    started = perf_counter()
                    scores = request.infer(frame[None], share_inputs=True, share_outputs=True)[OUTPUT_LAYER][0]
                    now = perf_counter()
                    inference_ms = (now - started) * 1000
                    displayed += 1
                    elapsed = now - last_report
                    if elapsed >= 1.0:
                        fps = displayed / elapsed
                        displayed = 0
                        last_report = now
                    cv2.imshow(WINDOW_NAME, render_prediction(frame, scores, fps, inference_ms))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
