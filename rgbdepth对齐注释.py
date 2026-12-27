# 导入时间差类，用于设置帧同步阈值与队列读取超时时间
from datetime import timedelta

# 导入OpenCV库，负责图像显示、像素融合、横向拼接等可视化交互
import cv2
# 导入Luxonis DepthAI SDK，重命名为dai，核心的设备控制、流水线构建与深度计算API
import depthai as dai


# 相机采集与深度计算的目标帧率，单位：帧/秒
FPS = 25.0
# RGB彩色相机的输出分辨率（宽×高），同时也是深度对齐的目标尺寸
RGB_SIZE = (1280, 960)
# 左右双目黑白相机的输出分辨率（宽×高），作为立体深度计算的输入
MONO_SIZE = (640, 400)
# OpenCV显示窗口的标题，同时提示退出按键
WINDOW = "RGB | Aligned depth | Overlay (Q or Esc to quit)"


# 生成预览拼接图：输入对齐后的RGB帧和深度帧，输出「原图+彩图+叠加」横向拼接图
def make_preview(rgb_bgr, depth_mm):
    # 校验RGB帧与深度帧的宽高是否一致，对齐后两者尺寸必须完全相同
    if rgb_bgr.shape[:2] != depth_mm.shape:
        # 尺寸不一致时抛出运行时异常，打印两者的尺寸差异
        raise RuntimeError(
            f"RGB shape {rgb_bgr.shape[:2]} and depth shape {depth_mm.shape} differ."
        )

    # 将单通道毫米级深度图转换为彩色伪彩图，限定有效深度范围为 300mm ~ 5000mm
    depth_color = dai.utility.colorizeDepthFrame(depth_mm, minDepth=300, maxDepth=5000)
    # 标记深度值为0的像素为无效区域（遮挡、过远、反光等无法计算深度的位置）
    invalid = depth_mm == 0
    # 彩色深度图中，无效深度区域统一置为纯黑色
    depth_color[invalid] = 0

    # 按权重融合RGB原图与彩色深度图：RGB占60%权重，深度图占40%权重，生成叠加效果
    overlay = cv2.addWeighted(rgb_bgr, 0.6, depth_color, 0.4, 0)
    # 叠加图中，无效深度区域保留原始RGB像素，不叠加深度颜色，视觉更干净
    overlay[invalid] = rgb_bgr[invalid]
    # 将RGB原图、彩色深度图、叠加融合图三张图水平拼接为一张完整预览图并返回
    return cv2.hconcat((rgb_bgr, depth_color, overlay))


# 在终端打印RGB-D帧的几何尺寸与相机内参信息，仅首帧调用
def print_frame_geometry(rgb_message, depth_message):     #终端打印尺寸和内参
    # 从RGB帧消息中获取变换对象，包含源尺寸、内参矩阵等几何元数据
    rgb_transform = rgb_message.getTransformation()
    # 获取RGB相机传感器原始采集的源图像宽度与高度
    source_width, source_height = rgb_transform.getSourceSize()
    # 双目相机的输入分辨率，取自顶部全局常量
    mono_width, mono_height = MONO_SIZE

    # 打印空行，提升终端输出可读性
    print()
    # 打印输出标题
    print("RGB-D frame geometry (width x height)")
    # 判断源尺寸是否有效（大于0）
    if source_width > 0 and source_height > 0:
        # 打印RGB传感器原始采集分辨率，来自帧元数据
        print(f"  CAM_A RGB source (frame metadata): {source_width} x {source_height}")
    else:
        # 源尺寸不可用时打印提示
        print("  CAM_A RGB source: unavailable in frame metadata")
    # 打印RGB输出帧的实际分辨率，即深度对齐的目标分辨率
    print(f"  CAM_A RGB output / alignment target: {rgb_message.getWidth()} x {rgb_message.getHeight()}")
    # 打印立体深度节点的输入分辨率，左右目各自使用该分辨率
    print(f"  StereoDepth inputs CAM_B and CAM_C (configured): {mono_width} x {mono_height} each")
    # 打印对齐到RGB视角后的深度图输出分辨率
    print(f"  Aligned depth output: {depth_message.getWidth()} x {depth_message.getHeight()}")

    # 检查变换对象中的内参数据是否有效
    if rgb_transform.isValid():
        # 打印对齐目标（RGB输出帧）的相机内参矩阵K，单位为像素
        print("  Alignment target intrinsics K (CAM_A output, pixels):")
        # 逐行打印内参矩阵，数值保留6位小数
        for row in rgb_transform.getIntrinsicMatrix():
            print("    [" + ", ".join(f"{value:.6f}" for value in row) + "]")
    else:
        # 内参不可用时打印提示
        print("  Alignment target intrinsics K: unavailable in frame metadata")
    # 强制刷新终端输出缓冲区，确保内容立即显示
    print(flush=True)


# 主函数：构建设备流水线、启动采集、循环读取帧并显示
def main():
    # 枚举所有已连接的OAK设备，若未检测到设备则直接退出程序并提示
    if not dai.Device.getAllAvailableDevices():
        raise SystemExit("No available OAK device. Connect the camera by USB and retry.")

    # 使用上下文管理器创建DepthAI流水线，退出with块时自动释放设备资源、停止流水线
    with dai.Pipeline() as pipeline:
        # 创建RGB彩色相机节点，绑定到CAM_A硬件插槽并完成初始化
        rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        # 创建左目黑白相机节点，绑定到CAM_B硬件插槽并完成初始化
        left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        # 创建右目黑白相机节点，绑定到CAM_C硬件插槽并完成初始化
        right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        # 创建立体深度计算节点，在设备端硬件完成双目视差计算与深度图生成
        stereo = pipeline.create(dai.node.StereoDepth)
        # 创建帧同步节点，按时间戳对齐RGB帧和深度帧，输出同步帧组
        sync = pipeline.create(dai.node.Sync)

        # 开启扩展视差模式，缩小最小可测距离，支持更近物体的深度检测
        stereo.setExtendedDisparity(True)
        # 设置帧同步阈值：两帧时间差在20毫秒以内，判定为同一时刻的同步帧
        sync.setSyncThreshold(timedelta(milliseconds=20))

        # 配置RGB相机输出：指定分辨率、帧率，开启硬件去畸变，返回输出端口对象
        rgb_out = rgb.requestOutput(RGB_SIZE, fps=FPS, enableUndistortion=True)
        # 配置左目相机输出参数，并直接链接到立体深度节点的左输入口
        left.requestOutput(MONO_SIZE, fps=FPS).link(stereo.left)
        # 配置右目相机输出参数，并直接链接到立体深度节点的右输入口
        right.requestOutput(MONO_SIZE, fps=FPS).link(stereo.right)

        # The same RGB stream defines the depth target and goes to the viewer.
        # 将RGB输出流链接到深度节点的对齐输入口，指定深度图对齐到该RGB的视角与分辨率
        rgb_out.link(stereo.inputAlignTo)
        # 将RGB输出流链接到同步节点的rgb输入端口，参与时间同步
        rgb_out.link(sync.inputs["rgb"])
        # 将立体深度节点输出的、已对齐到RGB的深度图，链接到同步节点的depth输入端口
        stereo.depth.link(sync.inputs["depth"])
        # 为同步节点的输出创建主机端队列，最多缓存4帧，队列满时新帧覆盖旧帧（非阻塞模式）
        queue = sync.out.createOutputQueue(maxSize=4, blocking=False)

        # 启动流水线：将配置下载到OAK设备，相机开始采集、深度开始计算
        pipeline.start()
        # 创建OpenCV显示窗口，设置为可自由缩放的模式
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        # 设置显示窗口的初始尺寸（宽×高），适配三图横向拼接的比例
        cv2.resizeWindow(WINDOW, 1440, 360)
        # 首帧标记位：只在第一帧打印几何信息，避免循环中重复输出
        first_frame = True
        try:
            # 主循环：只要设备流水线处于运行状态，就持续读取并显示帧
            while pipeline.isRunning():
                # 从队列中获取同步帧组，最长阻塞等待10秒，超时返回None
                group = queue.get(timedelta(seconds=10))
                # 超时未获取到帧时，抛出运行时异常
                if group is None:
                    raise RuntimeError("Timed out waiting for synchronized RGB and depth.")

                # 从同步帧组中取出RGB帧消息对象
                rgb_message = group["rgb"]
                # 从同步帧组中取出深度帧消息对象
                depth_message = group["depth"]
                # 将RGB帧消息转换为OpenCV支持的BGR格式numpy数组
                rgb_frame = rgb_message.getCvFrame()
                # 从深度帧消息中提取原始深度数据矩阵，单位为毫米
                depth_mm = depth_message.getFrame()
                # 调用预览生成函数，得到三图拼接的预览图像
                preview = make_preview(rgb_frame, depth_mm)
                # 判断是否为第一帧
                if first_frame:
                    # 首帧时打印帧几何尺寸与相机内参信息
                    print_frame_geometry(rgb_message, depth_message)
                    # 标记首帧已处理，后续循环不再执行打印
                    first_frame = False

                # 在指定窗口中显示拼接后的预览图像
                cv2.imshow(WINDOW, preview)
                # 等待1毫秒获取按键输入，按位与0xFF取低8位，屏蔽系统修饰键干扰
                key = cv2.waitKey(1) & 0xFF
                # 按下Q键或ESC键（键值27）时，退出主循环
                if key in (ord("q"), 27):
                    break
        finally:
            # 无论正常退出还是异常中断，都销毁所有OpenCV窗口，避免窗口残留
            cv2.destroyAllWindows()


# Python脚本入口：直接运行该文件时执行主函数
if __name__ == "__main__":
    main()
