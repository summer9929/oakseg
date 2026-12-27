"""OAK-D S2 车体走廊 End 及同一横截面道路宽度测量。"""
# & 'E:\OAK-demo\.oakseg-venv\Scripts\python.exe' 'E:\OAK-demo\rgb_depth_align.py'

import argparse
from contextlib import ExitStack
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
import sys
import time

import cv2
import depthai as dai
import numpy as np

import local_space_perception as perception
from oaksegofi import DEFAULT_MODEL, NN_SIZE, OUTPUT_LAYER, PROJECT_ROOT, create_inference_request


RGB_SIZE = NN_SIZE
MONO_SIZE = (640, 400)
# MONO_SIZE = (1280, 800)
ROAD_CLASS_ID = 1
MARK_CLASS_ID = 3
WINDOW = 'OAK Road Segmentation | Driving Corridor'
NO_FRAME_TIMEOUT_S = 10.0
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
END_COLOR = (0, 225, 255)
UNKNOWN_RESULT = perception.LocalSpaceResult(None, 'UNKNOWN', warning_reason='NO_FRAME')
STALE_RESULT = perception.LocalSpaceResult(None, 'UNKNOWN', warning_reason='STALE')
MEASUREMENT_COLUMNS = (
    'rgb_seq', 'rgb_host_us', 'rgb_device_us', 'end_rear_m', 'end_front_m', 'end_y_m', 'end_reason',
    'left_y_m', 'right_y_m', 'width_m', 'left_clipped', 'right_clipped',
    'dmin_rear_m', 'dmin_front_m', 'obstacle_x_m', 'obstacle_y_m', 'obstacle_z_m',
    'nearest_ground_front_m', 'first_section_front_m', 'warning_state', 'warning_reason',
    'ground_pitch_deg', 'ground_roll_deg', 'ground_height_m', 'ground_inlier_fraction', 'ground_rmse_m',
)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL, help='OpenVINO 道路分割模型')
    parser.add_argument('--extrinsics', type=Path, default=PROJECT_ROOT / 'camera_extrinsics.json',
                        help='当前项目的安装外参 JSON')
    parser.add_argument('--camera-height-m', type=float, help='覆盖 JSON 安装高度 tz（米），不替代每帧地面拟合')
    parser.add_argument('--vehicle-width-m', type=float, default=1.0, help='车辆有效宽度（米）')
    parser.add_argument('--safety-margin-m', type=float, default=.25, help='单侧横向安全余量（米）')
    parser.add_argument('--roi-x-min-m', type=float, default=0., help='道路 ROI 起点，距车头的前向净距（米）')
    parser.add_argument('--roi-x-max-m', type=float, default=perception.SpatialROI.roi_x_max_m,
                        help='道路 ROI 终点，距车头的前向净距（米）')
    parser.add_argument('--roi-width-m', type=float, default=perception.SpatialROI.roi_width_m,
                        help='在 End 处查找左右路缘的横向总宽（米），不改变车体走廊宽度')
    parser.add_argument('--measurements-csv', type=Path, help='将每次测量的时间和局部坐标写入新 CSV 文件')
    parser.add_argument('--min-depth-m', type=float, default=.001, help='有效 RGB 光轴深度下限（米）')
    parser.add_argument('--max-depth-m', type=float, default=perception.MAX_DEPTH_M,
                        help='有效 RGB 光轴深度上限（含端点，最大 20 米）')
    parser.add_argument('--fps', type=int, default=25, help='相机请求采集帧率')
    parser.add_argument('--max-frame-age-ms', type=float, default=500., help='测量结果允许显示的最大帧龄（毫秒）')

    corridor = parser.add_argument_group('道路边界和障碍物')
    continuity = perception.CorridorConfig
    corridor.add_argument('--depth-jump-threshold-m', type=float, default=continuity.depth_jump_threshold_m,
                          help='前景相对地面的轴向深度差阈值（米）')
    corridor.add_argument('--height-deviation-m', type=float, default=continuity.height_deviation_m,
                          help='障碍物最小离地高度（米）')
    corridor.add_argument('--min-vertical-support-m', type=float, default=continuity.min_vertical_support_m,
                          help='前景竖向深度一致性检查间距（米）')
    corridor.add_argument('--max-local-grade', type=float, default=continuity.max_local_grade,
                          help='路面法线与相机向上轴的最大夹角正切值（默认对应 60 度）')
    corridor.add_argument('--ground-tolerance-m', type=float, default=continuity.ground_tolerance_m,
                          help='拟合地面时点到平面的正交距离容差（米）')
    corridor.add_argument('--max-semantic-hole-m', type=float, default=continuity.max_semantic_hole_m,
                          help='允许有限修复的局部语义缺口长度（米）')
    corridor.add_argument('--max-normal-gap-fraction', type=float, default=continuity.max_normal_gap_fraction,
                          help='进入 NORMAL 时容许的近处地面缺测比例')

    neighbors = parser.add_argument_group('非通行点邻域支持')
    support = perception.NonpassableConfig
    neighbors.add_argument('--depth-neighbor-size', type=int, default=support.depth_neighbor_size,
                           help='深度邻域边长（像素，奇数）')
    neighbors.add_argument('--neighbor-stride-px', type=int, default=support.neighbor_stride_px,
                           help='邻域几何支持采样步长（像素）')
    neighbors.add_argument('--min-depth-neighbor-support', type=int, default=support.min_depth_neighbor_support,
                           help='可靠几何所需的最少邻点数')
    neighbors.add_argument('--min-nonpassable-support', type=int, default=support.min_nonpassable_support,
                           help='可靠非通行所需的最少同类邻点数')
    neighbors.add_argument('--depth-consistency-threshold-m', type=float, default=support.depth_consistency_threshold_m,
                           help='邻点轴向深度差的基准容差（米）')
    neighbors.add_argument('--depth-noise-m-per-m2', type=float, default=support.depth_noise_m_per_m2,
                           help='邻点深度容差的距离平方系数（米/平方米）')
    neighbors.add_argument('--max-neighbor-distance-m', type=float, default=support.max_neighbor_distance_m,
                           help='可靠邻点的最大三维间距（米）')

    warning = parser.add_argument_group('距离预警')
    warning.add_argument('--stop-distance-m', type=float, default=perception.LocalSpaceConfig.stop_distance_m,
                         help='请求停车的车头净距阈值（米）')
    warning.add_argument('--normal-distance-m', type=float, default=perception.LocalSpaceConfig.normal_distance_m,
                         help='有充分观测支持时进入 NORMAL 的车头净距下限（米）')
    args = parser.parse_args(argv)

    if args.fps <= 0 or not np.isfinite(args.max_frame_age_ms) or args.max_frame_age_ms <= 0:
        parser.error('采集帧率和帧龄上限须为有限正数')

    try:
        installation = perception.load_extrinsics(args.extrinsics, camera_height_m=args.camera_height_m)
        config = perception.LocalSpaceConfig(
            roi=perception.SpatialROI.from_front(
                args.vehicle_width_m, args.safety_margin_m, installation.front_offset_m,
                args.roi_x_min_m, args.roi_x_max_m, args.roi_width_m,
            ),
            depth_range=perception.DepthRange(args.min_depth_m, args.max_depth_m),
            corridor=perception.CorridorConfig(
                depth_jump_threshold_m=args.depth_jump_threshold_m,
                height_deviation_m=args.height_deviation_m,
                min_vertical_support_m=args.min_vertical_support_m,
                max_local_grade=args.max_local_grade,
                ground_tolerance_m=args.ground_tolerance_m,
                max_semantic_hole_m=args.max_semantic_hole_m,
                max_normal_gap_fraction=args.max_normal_gap_fraction,
            ),
            nonpassable=perception.NonpassableConfig(
                depth_neighbor_size=args.depth_neighbor_size,
                neighbor_stride_px=args.neighbor_stride_px,
                min_depth_neighbor_support=args.min_depth_neighbor_support,
                min_nonpassable_support=args.min_nonpassable_support,
                depth_consistency_threshold_m=args.depth_consistency_threshold_m,
                depth_noise_m_per_m2=args.depth_noise_m_per_m2,
                max_neighbor_distance_m=args.max_neighbor_distance_m,
            ),
            stop_distance_m=args.stop_distance_m,
            normal_distance_m=args.normal_distance_m,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return args, perception, config, installation


def _build_capture(pipeline, fps):
    rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setExtendedDisparity(False)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setSubpixelFractionalBits(3)
    stereo.initialConfig.setDepthUnit(dai.LengthUnit.MILLIMETER)
    stereo.initialConfig.setMedianFilter(dai.StereoDepthConfig.MedianFilter.KERNEL_5x5)
    speckle = stereo.initialConfig.postProcessing.speckleFilter
    speckle.enable = True
    speckle.speckleRange = 50
    speckle.differenceThreshold = 2

    rgb_out = rgb.requestOutput(
        RGB_SIZE, type=dai.ImgFrame.Type.BGR888p, resizeMode=dai.ImgResizeMode.CROP,
        fps=fps, enableUndistortion=True,
    )
    left.requestOutput(MONO_SIZE, fps=fps).link(stereo.left)
    right.requestOutput(MONO_SIZE, fps=fps).link(stereo.right)
    rgb_out.link(stereo.inputAlignTo)

    sync = pipeline.create(dai.node.Sync)
    sync.setRunOnHost(False)
    sync.setSyncThreshold(timedelta(seconds=.5 / fps))
    sync.setSyncAttempts(-1)
    rgb_out.link(sync.inputs['rgb'])
    stereo.depth.link(sync.inputs['depth'])
    return sync.out.createOutputQueue(maxSize=1, blocking=False)


def _check_first_frame(group):
    for name in ('rgb', 'depth'):
        frame = group[name]
        size = frame.getWidth(), frame.getHeight()
        if size != RGB_SIZE:
            raise ValueError(f'{name} 帧尺寸应为 {RGB_SIZE}，收到 {size}')
    if group['depth'].getType() != dai.ImgFrame.Type.RAW16:
        raise ValueError('相机对齐深度应为 RAW16 毫米值')
    rgb_K = np.asarray(group['rgb'].getTransformation().getIntrinsicMatrix(), dtype=np.float64)
    depth_K = np.asarray(group['depth'].getTransformation().getIntrinsicMatrix(), dtype=np.float64)
    for K in (rgb_K, depth_K):
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError('RGB-D 内参无效')
    if not np.allclose(rgb_K, depth_K, rtol=0, atol=1e-3):
        raise ValueError('RGB 与对齐深度内参不一致')


def _process_frame(group, request, perception, config, installation):
    rgb_frame = group['rgb']
    rgb = rgb_frame.getCvFrame()
    depth_mm = group['depth'].getFrame()
    transform = rgb_frame.getTransformation()
    K = np.asarray(transform.getIntrinsicMatrix(), dtype=np.float64)
    extrinsics = installation
    if extrinsics.camera_frame == 'physical_rgb':
        ext = transform.getExtrinsics()
        if ext.toCameraSocket != dai.CameraBoardSocket.CAM_A or not ext.hasValidRotationMatrix():
            raise ValueError('RGB 帧缺少到物理 CAM_A 的有效外参')
        extrinsics = extrinsics.for_rectified_rgb(ext.getTransformationMatrix(False, dai.LengthUnit.METER))

    scores = request.infer(rgb[None], share_inputs=True, share_outputs=True)[OUTPUT_LAYER][0]
    labels = np.argmax(scores, axis=0)
    mask = ((labels == ROAD_CLASS_ID) | (labels == MARK_CLASS_ID)).astype(np.uint8)
    return rgb, mask, perception.perceive_local_space(depth_mm, mask, K, config, extrinsics=extrinsics)


def _distance_text(value):
    return 'N/A' if value is None else f'{value:.2f} m'


def _measurement_lines(result, fps):
    section = result.width_section
    width = 'N/A' if section is None else f'{">=" if section.clipped else ""}{section.width_m:.2f} m'
    point = result.obstacle_xyz_m
    xyz = 'N/A' if point is None else f'({point[0]:.2f}, {point[1]:.2f}, {point[2]:.2f}) m'
    ground = result.ground
    quality = 'Ground: N/A' if ground is None else (
        f'Ground: pitch={ground.pitch_deg:.1f} deg, roll={ground.roll_deg:.1f} deg, '
        f'h={ground.height_m:.2f} m, inliers={ground.inlier_fraction:.0%}, RMSE={ground.rmse_m:.3f} m'
    )
    return (
        f'End Rear: {_distance_text(result.end_rear_m)}', f'End Front: {_distance_text(result.end_front_m)}',
        f'Dmin Rear: {_distance_text(result.dmin_rear_m)}', f'Dmin Front: {_distance_text(result.dmin_front_m)}',
        f'Width: {width}',
        f'State: {result.warning_state}', f'Reason: {result.warning_reason}',
        f'End: {result.end_reason}', f'FPS: {fps:.1f}',
        f'Obstacle XYZ: {xyz}', f'Near ground (front): {_distance_text(result.nearest_ground_front_m)}',
        f'Full section (front): {_distance_text(result.first_section_front_m)}', quality,
    )


def _write_measurement(writer, rgb_frame, result):
    # 路缘、白点和实测障碍物坐标统一采用后轴 FLU。缺测保留空列，负净距原样输出。
    section = result.width_section
    width = (None,) * 5 if section is None else (
        section.left_y_m, section.right_y_m, section.width_m, section.left_clipped, section.right_clipped)
    ground = result.ground
    quality = (None,) * 5 if ground is None else (
        ground.pitch_deg, ground.roll_deg, ground.height_m, ground.inlier_fraction, ground.rmse_m)
    point = result.obstacle_xyz_m if result.obstacle_xyz_m is not None else (None,) * 3
    writer.writerow((rgb_frame.getSequenceNum(), round(rgb_frame.getTimestamp().total_seconds() * 1e6),
                     round(rgb_frame.getTimestampDevice().total_seconds() * 1e6),
                     result.end_rear_m, result.end_front_m, result.end_xy_m[1] if result.end_xy_m else None,
                     result.end_reason, *width, result.dmin_rear_m, result.dmin_front_m, *point,
                     result.nearest_ground_front_m, result.first_section_front_m,
                     result.warning_state, result.warning_reason, *quality))


def _render_preview(rgb, mask, result, fps=0.):
    image = rgb.copy()
    if mask is not None:
        green = np.zeros_like(rgb)
        green[..., 1] = 255
        cv2.copyTo(cv2.addWeighted(rgb, .65, green, .35, 0), mask, image)
    if result.end_pixels is not None:
        left, marker, right = result.end_pixels
        for color, thickness in ((BLACK, 5), (END_COLOR, 3)):
            cv2.line(image, left, right, color, thickness, cv2.LINE_AA)
            for x, y in (left, right):
                cv2.line(image, (x, y - 9), (x, y + 9), color, thickness, cv2.LINE_AA)
        if result.end_reason == 'ROAD_EDGE':
            cv2.circle(image, marker, 6, BLACK, -1, cv2.LINE_AA)
            cv2.circle(image, marker, 4, WHITE, -1, cv2.LINE_AA)
    # 固定四行，直接绘制在 RGB 上；状态切换和缺测都不改变画布尺寸。
    cv2.convertScaleAbs(image[:88], dst=image[:88], alpha=.3)
    positions = ((12, 19), (182, 19), (355, 19), (534, 19), (722, 19),
                 (12, 40), (205, 40), (592, 40), (778, 40),
                 (12, 61), (350, 61), (620, 61), (12, 81))
    for text, pos in zip(_measurement_lines(result, fps), positions):
        scale = .55 if pos[1] == 19 else .48
        cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)
    return image


def _frame_age_ms(capture_s):
    return (dai.Clock.now().total_seconds() - capture_s) * 1000


def _result_for_age(result, age_ms, max_frame_age_ms):
    """过期或时间戳超前的结果不得继续携带有效预警和空间坐标。"""
    return result if 0 <= age_ms <= max_frame_age_ms else STALE_RESULT


def _preview_loop(pipeline, queue, request, perception, config, installation, fps, max_frame_age_ms, writer):
    blank = np.zeros((*RGB_SIZE[::-1], 3), dtype=np.uint8)
    cv2.imshow(WINDOW, _render_preview(blank, None, UNKNOWN_RESULT))
    last_received = report_at = time.monotonic()
    last_capture = displayed_capture = None
    rejected_capture = -float('inf')
    checked_first_frame = False
    displayed_result = UNKNOWN_RESULT
    pending = active = None
    output_fps = 0.
    shown = 0
    sync_limit_s = .5 / fps + .000001

    with ThreadPoolExecutor(max_workers=1) as workers:
        while pipeline.isRunning():
            accepted_rgb = preview = None
            group = queue.tryGet()
            if group is not None:
                rgb_ts = group['rgb'].getTimestamp()
                depth_ts = group['depth'].getTimestamp()
                capture_s = min(rgb_ts, depth_ts).total_seconds()
                if last_capture is None or capture_s > last_capture:
                    last_capture = capture_s
                    if abs((rgb_ts - depth_ts).total_seconds()) > sync_limit_s:
                        rejected_capture = capture_s
                        pending = displayed_capture = None
                        displayed_result = UNKNOWN_RESULT
                        cv2.imshow(WINDOW, _render_preview(blank, None, displayed_result, output_fps))
                    else:
                        if not checked_first_frame:
                            _check_first_frame(group)
                            checked_first_frame = True
                        last_received = time.monotonic()
                        pending = group, capture_s
                        accepted_rgb = group['rgb']

            if active is not None and active[0].done():
                future, capture_s, rgb_frame = active
                active = None
                if capture_s > rejected_capture:
                    rgb, mask, displayed_result = future.result()
                    displayed_capture = capture_s
                    preview = _render_preview(rgb, mask, displayed_result, output_fps)

            if active is None and pending is not None:
                next_group, capture_s = pending
                pending = None
                if 0 <= _frame_age_ms(capture_s) <= max_frame_age_ms:
                    future = workers.submit(_process_frame, next_group, request, perception, config, installation)
                    active = future, capture_s, next_group['rgb']

            # 新结果在绘制完成后检查一次帧龄，等待下一帧期间也主动撤销过期预警。
            if displayed_capture is not None:
                displayed_result = _result_for_age(displayed_result, _frame_age_ms(displayed_capture), max_frame_age_ms)
                if displayed_result is STALE_RESULT:
                    displayed_capture = None
                    cv2.imshow(WINDOW, _render_preview(blank, None, STALE_RESULT, output_fps))
                elif preview is not None:
                    cv2.imshow(WINDOW, preview)
                    shown += 1
                    if writer is not None:
                        _write_measurement(writer, rgb_frame, displayed_result)
            if ((displayed_result is UNKNOWN_RESULT or displayed_result is STALE_RESULT)
                    and accepted_rgb is not None and 0 <= _frame_age_ms(last_capture) <= max_frame_age_ms):
                displayed_result = UNKNOWN_RESULT
                cv2.imshow(WINDOW, _render_preview(accepted_rgb.getCvFrame(), None, displayed_result, output_fps))
                displayed_capture = last_capture

            now = time.monotonic()
            if now - last_received > NO_FRAME_TIMEOUT_S:
                raise RuntimeError('同步 RGB-D 帧接收超时')
            elapsed = now - report_at
            if elapsed >= 1:
                output_fps = shown / elapsed
                print(' | '.join(_measurement_lines(displayed_result, output_fps)), flush=True)
                shown = 0
                report_at = now

            key = cv2.waitKey(1 if group is not None else 5) & 0xFF
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
        raise RuntimeError('DepthAI 采集管线已停止')


def main(argv=None):
    args, perception, config, installation = _parse_args(argv)
    try:
        if dai.__version__.split('.', 1)[0] != '3':
            raise RuntimeError(f'需要 DepthAI v3，当前版本为 {dai.__version__}')
        if not dai.Device.getAllAvailableDevices():
            raise RuntimeError('DepthAI 未发现可用的 OAK 相机')
        request = create_inference_request(args.model.expanduser())
        with dai.Pipeline() as pipeline, ExitStack() as stack:
            if pipeline.getDefaultDevice().getPlatform() != dai.Platform.RVC2:
                raise RuntimeError('本脚本使用 OAK-D S2（RVC2）的相机端深度对齐')
            queue = _build_capture(pipeline, args.fps)
            writer = None
            if args.measurements_csv:
                stream = stack.enter_context(args.measurements_csv.open('x', newline='', encoding='utf-8-sig'))
                writer = csv.writer(stream)
                writer.writerow(MEASUREMENT_COLUMNS)
            pipeline.start()
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            try:
                _preview_loop(pipeline, queue, request, perception, config, installation, args.fps,
                              args.max_frame_age_ms, writer)
            finally:
                cv2.destroyAllWindows()
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(' | '.join(_measurement_lines(UNKNOWN_RESULT, 0.)), flush=True)
        print(f'运行失败：{error}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
