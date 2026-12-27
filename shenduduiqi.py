#rgb与深度对齐-1211
from datetime import timedelta

import cv2
import depthai as dai
import numpy as np


# =========================================================
# 1. 相机参数
# =========================================================

RGB_SIZE = (1280, 960)
MONO_SIZE = (640, 400)

FPS = 25
SYNC_MS = 20

# 双目深度配置
ENABLE_LR_CHECK = True
ENABLE_SUBPIXEL = True
ENABLE_EXTENDED = False

# 深度图可视化范围，单位 mm
MAX_DEPTH_MM = 12000


# =========================================================
# 2. 创建 DepthAI v3 Pipeline
# =========================================================

def create_pipeline():

    pipeline = dai.Pipeline()

    # RGB 相机
    rgb = pipeline.create(dai.node.Camera).build(
        dai.CameraBoardSocket.CAM_A
    )

    # 左单目相机
    left = pipeline.create(dai.node.Camera).build(
        dai.CameraBoardSocket.CAM_B
    )

    # 右单目相机
    right = pipeline.create(dai.node.Camera).build(
        dai.CameraBoardSocket.CAM_C
    )

    # 双目深度节点
    stereo = pipeline.create(dai.node.StereoDepth)

    # RGB-D 同步节点
    sync = pipeline.create(dai.node.Sync)

    # RGB 图像输出
    rgb_out = rgb.requestOutput(
        size=RGB_SIZE,
        fps=FPS,
        enableUndistortion=True
    )

    # 左右单目图像输出
    left_out = left.requestOutput(
        size=MONO_SIZE,
        fps=FPS
    )

    right_out = right.requestOutput(
        size=MONO_SIZE,
        fps=FPS
    )

    # 双目深度配置
    stereo.setLeftRightCheck(ENABLE_LR_CHECK)
    stereo.setSubpixel(ENABLE_SUBPIXEL)
    stereo.setExtendedDisparity(ENABLE_EXTENDED)


    #查看实际深度配置
    # =========================================================
    # 打印 StereoDepth 初始配置
    # =========================================================

    cfg = stereo.initialConfig

    print("\n========== StereoDepth Config ==========")

    print("Subpixel:", cfg.getSubpixel())

    print("Subpixel Fractional Bits:",
        cfg.getSubpixelFractionalBits())

    print("Median Filter:",
        cfg.getMedianFilter())

    print("Left Right Check:",
        cfg.getLeftRightCheck())

    print("Extended Disparity:",
        cfg.getExtendedDisparity())

    print("Confidence Threshold:",
        cfg.getConfidenceThreshold())

    print("LR Check Threshold:",
        cfg.getLeftRightCheckThreshold())

    print("Speckle Filter:",
        cfg.postProcessing.speckleFilter.enable)

    print("Spatial Filter:",
        cfg.postProcessing.spatialFilter.enable)

    print("Temporal Filter:",
        cfg.postProcessing.temporalFilter.enable)

    print("Decimation Factor:",
        cfg.postProcessing.decimationFilter.decimationFactor)

    print("========================================\n")



    # 左右目连接双目深度节点
    left_out.link(stereo.left)
    right_out.link(stereo.right)

    # 将深度图对齐至 RGB 图像
    # 适用于 OAK-D S2 / RVC2
    rgb_out.link(stereo.inputAlignTo)

    # RGB-D 时间同步
    sync.setSyncThreshold(
        timedelta(milliseconds=SYNC_MS)
    )

    rgb_out.link(sync.inputs["rgb"])
    stereo.depth.link(sync.inputs["depth"])

    # 创建输出队列
    queue = sync.out.createOutputQueue()

    return pipeline, queue


# =========================================================
# 3. 深度图伪彩色显示
# =========================================================

def colorize_depth(depth):

    # 将毫米深度映射到 0~255
    # 仅用于可视化，不改变原始深度数据
    depth_8bit = np.clip(
        depth.astype(np.float32) / MAX_DEPTH_MM * 255,
        0,
        255
    ).astype(np.uint8)

    # 生成伪彩色深度图
    depth_color = cv2.applyColorMap(
        depth_8bit,
        cv2.COLORMAP_TURBO
    )

    # 无效深度显示为黑色
    depth_color[depth == 0] = (0, 0, 0)

    return depth_color


# =========================================================
# 4. 主程序
# =========================================================

def main():

    print("DepthAI version:", dai.__version__)
    print("Press Q or ESC to exit.")

    pipeline, queue = create_pipeline()

    # 只初始化一次，放在循环外部
    first_frame = True

    with pipeline:

        pipeline.start()

        try:

            while pipeline.isRunning():

                # 获取同步后的 RGB-D 数据
                group = queue.get()

                rgb_msg = group["rgb"]
                depth_msg = group["depth"]

                # 第一帧时打印相机信息
                if first_frame:
                    # 获取实际输出帧对应的相机内参
                    K_rgb = np.asarray(
                        rgb_msg.getTransformation().getIntrinsicMatrix()
                    )

                    K_depth = np.asarray(
                        depth_msg.getTransformation().getIntrinsicMatrix()
                    )

                    print("RGB Intrinsics:\n", K_rgb)
                    print("Depth Intrinsics:\n", K_depth)

                    print(
                        "Intrinsics Equal:",
                        np.allclose(K_rgb, K_depth, rtol=0, atol=1e-3)
                    )

                    print("fx =", K_rgb[0, 0])
                    print("fy =", K_rgb[1, 1])
                    print("cx =", K_rgb[0, 2])
                    print("cy =", K_rgb[1, 2])
                    print("\n========== Camera Info ==========")

                    print("RGB Source Size:",
                          rgb_msg.getTransformation().getSourceSize())

                    print("RGB Output Size:",
                          (rgb_msg.getWidth(),
                           rgb_msg.getHeight()))

                    print("RGB Sensor Mode:",
                          rgb_msg.getSensorMode())

                    print("RGB Sensor FPS:",
                          rgb_msg.getFps())

                    print("Depth Output Size:",
                          (depth_msg.getWidth(),
                           depth_msg.getHeight()))

                    print("=================================\n")

                    first_frame = False

                # RGB 图像
                rgb = rgb_msg.getCvFrame()

                # 原始对齐深度图
                depth = depth_msg.getFrame()

                # 检查 RGB 与深度尺寸
                if depth.shape != rgb.shape[:2]:
                    raise RuntimeError(
                        f"RGB={rgb.shape}, "
                        f"Depth={depth.shape}"
                    )

                # 检查深度数据类型
                if depth.dtype != np.uint16:
                    raise RuntimeError(
                        f"Unexpected depth dtype: {depth.dtype}"
                    )

                # 深度图伪彩色显示
                depth_color = colorize_depth(depth)

                # RGB 图像预览
                cv2.imshow(
                    "RGB",
                    cv2.resize(rgb, (800, 600))
                )

                # 对齐深度图预览
                cv2.imshow(
                    "Aligned Depth",
                    cv2.resize(
                        depth_color,
                        (800, 600),
                        interpolation=cv2.INTER_NEAREST
                    )
                )

                # 按 Q 或 ESC 退出
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break

        finally:

            cv2.destroyAllWindows()


if __name__ == "__main__":

    main()