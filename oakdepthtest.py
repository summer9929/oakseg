 # 测量前方同一横线上的深度，输出五个横线（每个横线上的值代表这条线上的深度中值）
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import depthai as dai
import numpy as np


# =========================================================
# 1. 实验参数
# =========================================================

RGB_SIZE = (1280, 960)
MONO_SIZE = (1280, 800)

FPS = 15
SYNC_MS = 20

# 双目深度配置
ENABLE_LR_CHECK = True
ENABLE_SUBPIXEL = True
ENABLE_EXTENDED = False

# 水平测量线数量
NUM_LINES = 5

# 单次连续实验记录帧数
RECORD_FRAMES = 100

# 深度曲线显示上限，单位 m
PLOT_MAX_DEPTH = 12.0

# 异常值统计的最小诊断阈值，单位 m
MIN_OUTLIER_THRESHOLD = 0.05

# 默认测量区域 (x, y, width, height)
# 使用 E 键可重新选择道路测量区域
DEFAULT_ROI = (448, 576, 384, 288)

COLORS = [
    (200, 50, 180),
    (255, 100, 30),
    (220, 200, 0),
    (0, 165, 255),
    (0, 0, 255),
]

SAVE_DIR = Path("depth_experiment") / datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

SAVE_DIR.mkdir(parents=True, exist_ok=True)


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

    # RGB 输出：1280 × 960
    rgb_out = rgb.requestOutput(
        size=RGB_SIZE,
        fps=FPS,
        enableUndistortion=True
    )

    # 左右目输出：1280 × 800
    left_out = left.requestOutput(
        size=MONO_SIZE,
        fps=FPS
    )

    right_out = right.requestOutput(
        size=MONO_SIZE,
        fps=FPS
    )

    # 深度计算参数
    stereo.setLeftRightCheck(ENABLE_LR_CHECK)
    stereo.setExtendedDisparity(ENABLE_EXTENDED)
    stereo.setSubpixel(ENABLE_SUBPIXEL)

    # 左右目连接 StereoDepth
    left_out.link(stereo.left)
    right_out.link(stereo.right)

    # OAK-D S2 / RVC2 深度对齐方式
    rgb_out.link(stereo.inputAlignTo)

    # RGB-D 时间同步
    sync.setSyncThreshold(
        timedelta(milliseconds=SYNC_MS)
    )

    rgb_out.link(sync.inputs["rgb"])
    stereo.depth.link(sync.inputs["depth"])

    # DepthAI v3 输出队列
    queue = sync.out.createOutputQueue()

    return pipeline, queue


# =========================================================
# 3. 获取水平测量线
# =========================================================

def get_scanlines(depth, roi):

    x, y, w, h = roi

    # 在 ROI 内均匀选取五条测量线
    rows = np.linspace(
        y,
        y + h - 1,
        NUM_LINES
    ).astype(int)

    profiles = []

    for row in rows:

        # 读取原始毫米深度
        line_mm = depth[row, x:x + w].copy()

        # 转换为米
        line_m = line_mm.astype(np.float32) / 1000.0

        profiles.append(line_m)

    return rows, np.asarray(profiles)


# =========================================================
# 4. 深度统计
# =========================================================

def calculate_statistics(line_m):

    # 初始实验范围，需要通过实际测试确定，深度范围为0.5m-10m
    MIN_DEPTH_M = 0.5
    MAX_DEPTH_M = 10.0

    valid_mask = (
        np.isfinite(line_m)
        & (line_m >= MIN_DEPTH_M)
        & (line_m <= MAX_DEPTH_M)
    )

    valid = line_m[valid_mask]

    valid_ratio = 100.0 * valid.size / line_m.size

    if valid.size == 0:

        return {
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "mad": np.nan,
            "min": np.nan,
            "max": np.nan,
            "valid_ratio": 0.0,
            "outlier_ratio": np.nan,
            "threshold": np.nan,
        }

    mean = np.mean(valid)

    median = np.median(valid)

    std = np.std(valid)

    # 中值绝对偏差
    mad = np.median(np.abs(valid - median))

    # 鲁棒离散程度估计
    robust_sigma = 1.4826 * mad

    # 仅用于实验统计的异常值诊断阈值
    threshold = max(
        MIN_OUTLIER_THRESHOLD,
        3.0 * robust_sigma
    )

    residual = np.abs(valid - median)

    outlier_ratio = (
        100.0 * np.count_nonzero(
            residual > threshold
        ) / valid.size
    )

    return {
        "mean": float(mean),
        "median": float(median),
        "std": float(std),
        "mad": float(mad),
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
        "valid_ratio": float(valid_ratio),
        "outlier_ratio": float(outlier_ratio),
        "threshold": float(threshold),
    }


# =========================================================
# 5. 绘制原始深度伪彩图
# =========================================================

def colorize_depth(depth):

    max_mm = PLOT_MAX_DEPTH * 1000.0

    # 只用于显示，不修改原始深度
    depth_8bit = np.clip(
        depth.astype(np.float32) / max_mm * 255,
        0,
        255
    ).astype(np.uint8)

    color = cv2.applyColorMap(
        depth_8bit,
        cv2.COLORMAP_TURBO
    )

    # 无效深度显示为黑色
    color[depth == 0] = (0, 0, 0)

    return color


# =========================================================
# 6. 在图像上绘制测量线
# =========================================================

def draw_scanlines(image, rows, roi, stats):

    x, y, w, h = roi

    result = image.copy()

    # 测量区域边界
    cv2.rectangle(
        result,
        (x, y),
        (x + w - 1, y + h - 1),
        (255, 255, 255),
        1
    )

    for i, row in enumerate(rows):

        color = COLORS[i]

        cv2.line(
            result,
            (x, row),
            (x + w - 1, row),
            color,
            2
        )

        text = (
            f"L{i + 1}: "
            f"{stats[i]['median']:.2f} m"
        )

        cv2.putText(
            result,
            text,
            (x, max(20, row - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return result


# =========================================================
# 7. 实时绘制深度曲线
# =========================================================

def draw_depth_profiles(profiles, stats, rows, roi):

    canvas = np.full(
        (650, 1200, 3),
        245,
        dtype=np.uint8
    )

    x0, y0 = 75, 65
    plot_w, plot_h = 1060, 330
    bottom = y0 + plot_h

    # 坐标轴
    cv2.line(
        canvas,
        (x0, y0),
        (x0, bottom),
        (50, 50, 50),
        2
    )

    cv2.line(
        canvas,
        (x0, bottom),
        (x0 + plot_w, bottom),
        (50, 50, 50),
        2
    )

    # 深度坐标刻度
    for z in np.linspace(0, PLOT_MAX_DEPTH, 7):

        py = int(
            bottom - z / PLOT_MAX_DEPTH * plot_h
        )

        cv2.line(
            canvas,
            (x0, py),
            (x0 + plot_w, py),
            (210, 210, 210),
            1
        )

        cv2.putText(
            canvas,
            f"{z:.1f}",
            (12, py + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (60, 60, 60),
            1
        )

    # 横向像素坐标刻度
    roi_x, _, roi_w, _ = roi

    for j in range(6):

        ratio = j / 5

        px = int(x0 + ratio * plot_w)

        u = int(roi_x + ratio * (roi_w - 1))

        cv2.line(
            canvas,
            (px, y0),
            (px, bottom),
            (220, 220, 220),
            1
        )

        cv2.putText(
            canvas,
            str(u),
            (px - 15, bottom + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (60, 60, 60),
            1
        )

    # 标题
    cv2.putText(
        canvas,
        "Horizontal Depth Profiles (m)",
        (75, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (30, 30, 30),
        2
    )

    # 绘制五条深度曲线
    for i, line in enumerate(profiles):

        color = COLORS[i]

        n = len(line)

        # 无效像素或超出显示范围时断开曲线
        visible = (
            np.isfinite(line)
            & (line > 0)
            & (line <= PLOT_MAX_DEPTH)
        )

        valid_indices = np.flatnonzero(visible)

        # 分割连续索引，避免跨越无效深度连线
        segments = np.split(
            valid_indices,
            np.where(np.diff(valid_indices) > 1)[0] + 1
        )

        for segment in segments:

            if segment.size == 0:
                continue

            px = x0 + segment / max(n - 1, 1) * plot_w

            py = (
                bottom
                - line[segment] / PLOT_MAX_DEPTH * plot_h
            )

            points = np.column_stack(
                (px, py)
            ).astype(np.int32)

            if len(points) >= 2:

                cv2.polylines(
                    canvas,
                    [points],
                    False,
                    color,
                    2
                )

            else:

                cv2.circle(
                    canvas,
                    tuple(points[0]),
                    2,
                    color,
                    -1
                )

        # 在曲线下方显示统计结果
        s = stats[i]

        text = (
            f"L{i + 1}  Row={rows[i]}  "
            f"Mean={s['mean']:.3f}  "
            f"Median={s['median']:.3f}  "
            f"Std={s['std']:.3f}  "
            f"MAD={s['mad']:.3f}  "
            f"Valid={s['valid_ratio']:.1f}%  "
            f"Outlier={s['outlier_ratio']:.1f}%"
        )

        cv2.putText(
            canvas,
            text,
            (20, 465 + i * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            1
        )

    return canvas


# =========================================================
# 8. 保存单帧实验数据
# =========================================================

def save_snapshot(
    rgb,
    depth,
    profiles,
    stats,
    rows,
    roi,
    plot
):

    name = datetime.now().strftime(
        "%H%M%S_%f"
    )

    folder = SAVE_DIR / f"snapshot_{name}"

    folder.mkdir(parents=True, exist_ok=True)

    # RGB 原图
    cv2.imwrite(
        str(folder / "rgb.png"),
        rgb
    )

    # 保存 16 位毫米深度图
    cv2.imwrite(
        str(folder / "depth_mm.png"),
        depth
    )

    # 深度曲线
    cv2.imwrite(
        str(folder / "profiles.png"),
        plot
    )

    # 保存每个像素的深度值
    x, _, w, _ = roi

    u = np.arange(x, x + w)

    csv_data = np.column_stack(
        (u, profiles.T)
    )

    np.savetxt(
        folder / "depth_profiles.csv",
        csv_data,
        delimiter=",",
        header="u," + ",".join(
            f"L{i + 1}_m" for i in range(NUM_LINES)
        ),
        comments="",
        fmt="%.6f"
    )

    # 保存统计结果
    result = []

    for i, s in enumerate(stats):

        result.append({
            "line": i + 1,
            "row": int(rows[i]),
            **s
        })

    with open(
        folder / "statistics.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=result[0].keys()
        )

        writer.writeheader()
        writer.writerows(result)

    with open(
        folder / "roi.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump({
            "roi": [int(v) for v in roi],
            "rows": rows.tolist(),
            "depth_unit": "mm",
        }, f, indent=4)

    print(f"Snapshot saved: {folder}")


# =========================================================
# 9. 保存连续多帧实验数据
# =========================================================

def save_recording(records, profile_buffer, rows, roi):

    name = datetime.now().strftime("%H%M%S_%f")

    folder = SAVE_DIR / f"record_{name}"

    folder.mkdir(parents=True, exist_ok=True)

    # 每帧、每条横线的统计数据
    with open(
        folder / "time_statistics.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    # 保存连续多帧的完整横线深度
    np.savez_compressed(
        folder / "profiles_sequence.npz",
        profiles=np.asarray(profile_buffer),
        rows=rows,
        roi=np.asarray(roi),
        unit="m"
    )

    print(f"Recording saved: {folder}")


# =========================================================
# 10. 主程序
# =========================================================

def main():

    print("DepthAI version:", dai.__version__)

    print("Controls:")
    print("E: Select measurement ROI")
    print("S: Save current RGB-D snapshot")
    print("R: Record 100 synchronized frames")
    print("Q / ESC: Exit")

    # 保存实验配置
    with open(
        SAVE_DIR / "config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump({
            "depthai_version": dai.__version__,
            "rgb_size": RGB_SIZE,
            "mono_size": MONO_SIZE,
            "fps": FPS,
            "sync_ms": SYNC_MS,
            "lr_check": ENABLE_LR_CHECK,
            "subpixel": ENABLE_SUBPIXEL,
            "extended_disparity": ENABLE_EXTENDED,
            "num_lines": NUM_LINES,
            "record_frames": RECORD_FRAMES,
            "min_outlier_threshold_m":
                MIN_OUTLIER_THRESHOLD,
            "other_stereo_settings":
                "SDK defaults"
        }, f, indent=4)

    pipeline, queue = create_pipeline()

    roi = DEFAULT_ROI

    recording = False

    records = []
    profile_buffer = []

    with pipeline:

        pipeline.start()

        try:

            while pipeline.isRunning():

                group = queue.get()

                rgb_msg = group["rgb"]

                depth_msg = group["depth"]

                rgb = rgb_msg.getCvFrame()

                depth = depth_msg.getFrame()

                # 检查 RGB-D 对齐结果
                if depth.shape != rgb.shape[:2]:

                    raise RuntimeError(
                        "RGB-depth shape mismatch: "
                        f"RGB={rgb.shape}, "
                        f"Depth={depth.shape}"
                    )

                if depth.dtype != np.uint16:

                    raise RuntimeError(
                        f"Unexpected depth dtype: "
                        f"{depth.dtype}"
                    )

                # RGB 与深度时间差
                rgb_t = rgb_msg.getTimestampDevice()

                depth_t = depth_msg.getTimestampDevice()

                sync_error_ms = abs(
                    (rgb_t - depth_t).total_seconds()
                ) * 1000.0

                # 提取水平深度线
                rows, profiles = get_scanlines(
                    depth,
                    roi
                )

                stats = [
                    calculate_statistics(line)
                    for line in profiles
                ]

                # 显示 RGB 图像
                rgb_vis = draw_scanlines(
                    rgb,
                    rows,
                    roi,
                    stats
                )

                # 显示深度图
                depth_vis = draw_scanlines(
                    colorize_depth(depth),
                    rows,
                    roi,
                    stats
                )

                # 显示深度曲线
                plot = draw_depth_profiles(
                    profiles,
                    stats,
                    rows,
                    roi
                )

                cv2.putText(
                    rgb_vis,
                    f"Sync: {sync_error_ms:.2f} ms",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                # 连续多帧记录
                if recording and sync_error_ms <= SYNC_MS:

                    frame_id = len(profile_buffer)

                    profile_buffer.append(
                        profiles.copy()
                    )

                    for i, s in enumerate(stats):

                        records.append({
                            "frame": frame_id,
                            "timestamp_s":
                                depth_t.total_seconds(),
                            "sync_error_ms": sync_error_ms,
                            "line": i + 1,
                            "row": int(rows[i]),
                            **s
                        })

                    cv2.putText(
                        rgb_vis,
                        (
                            f"REC {len(profile_buffer)}"
                            f"/{RECORD_FRAMES}"
                        ),
                        (15, 65),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                    if len(profile_buffer) >= RECORD_FRAMES:

                        save_recording(
                            records,
                            profile_buffer,
                            rows,
                            roi
                        )

                        recording = False

                # 窗口缩放只影响显示
                cv2.imshow(
                    "RGB Scanlines",
                    cv2.resize(rgb_vis, (800, 600))
                )

                cv2.imshow(
                    "Aligned Depth",
                    cv2.resize(depth_vis, (800, 600))
                )

                cv2.imshow(
                    "Depth Profiles",
                    plot
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):

                    break

                elif key == ord("e") and not recording:

                    # 在原始分辨率图像上选择 ROI
                    cv2.namedWindow(
                        "Select Road ROI",
                        cv2.WINDOW_NORMAL
                    )

                    selected = cv2.selectROI(
                        "Select Road ROI",
                        rgb,
                        showCrosshair=True,
                        fromCenter=False
                    )

                    cv2.destroyWindow(
                        "Select Road ROI"
                    )

                    if selected[2] > 1 and selected[3] > 5:

                        roi = tuple(
                            int(v) for v in selected
                        )

                        print("New ROI:", roi)

                elif key == ord("s"):

                    save_snapshot(
                        rgb,
                        depth,
                        profiles,
                        stats,
                        rows,
                        roi,
                        plot
                    )

                elif key == ord("r") and not recording:

                    records = []
                    profile_buffer = []

                    recording = True

                    # 保存开始记录时的完整 RGB-D 数据
                    save_snapshot(
                        rgb,
                        depth,
                        profiles,
                        stats,
                        rows,
                        roi,
                        plot
                    )

                    print("Recording started.")

        finally:

            cv2.destroyAllWindows()


if __name__ == "__main__":

    main()