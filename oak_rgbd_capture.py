#!/usr/bin/env python3
#保留 5 bit 亚像素精度（比3bit精度高），不开启中值滤波、空间滤波和时间滤波，不开启斑点滤波。
"""Capture spatially aligned, timestamp-synchronized OAK-D S2 RGB-D pairs.
Place this script at the project root. Requires DepthAI v3, OpenCV, NumPy.
保存的Depth PNG是16位数值深度图，不是伪彩色深度图。+++之前的Odin1数据集采用深度米数乘以256的编码方式，而本次OAK-D采集直接保存毫米值。
Space-保存当前一对RGB-D图像   R-开始或暂停连续采集    Q-退出程序-Esc
每秒最多保存5对RGB-D图像： python oak_rgbd_capture.py --record --save-fps 5 #不加--record 时默认就是预览，不会自动保存。
#保存到指定位置：--output ./oakdata/my_session_001   # --max-pairs 100 保存上限100组
#完整示例：python oak_rgbd_capture.py --save-fps 5 --output ./oakdata/my_session_002 --max-pairs 60
"""
import argparse
import csv
import json
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
RGB_SENSOR_SIZE = (1352, 1012)  #  (1352, 1012) (2024, 1520)
RGB_SIZE = (1280, 960)  # width, height
# STEREO_SIZE = (640, 400)
STEREO_SIZE = (1280, 800)
FPS = 25.0
SYNC_MS = 20.0
USE_SPEC_BASELINE = False  # Use the calibrated baseline to convert disparity to depth.
WINDOW = 'OAK RGB-D Capture'
FIELDS = ('session_id', 'pair_id', 'image_path', 'depth_path',
          'rgb_host_ts_us', 'depth_host_ts_us', 'rgb_device_ts_us',
          'depth_device_ts_us', 'sync_diff_ms', 'device_diff_ms',
          'rgb_sequence', 'depth_sequence', 'saved_utc', 'valid_depth_pct')


def timestamp_us(t):
    # DepthAI Python timestamps are timedeltas from monotonic clock origins.
    return (t.days * 86400 + t.seconds) * 1_000_000 + t.microseconds


def build_pipeline(dai):
    pipeline = dai.Pipeline()
    if pipeline.getDefaultDevice().getPlatform() != dai.Platform.RVC2:
        raise RuntimeError('This script targets OAK-D S2 (RVC2).')
    rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A, RGB_SENSOR_SIZE, FPS)
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = pipeline.create(dai.node.StereoDepth)
    sync = pipeline.create(dai.node.Sync)
    #旧版：开中值滤波、3bit、用 FAST_ACCURACY 预设打底 → 关扩展视差、开 5-bit 亚像素（因此弃用中值滤波）→ 开左右一致性检查去遮挡坏点 → 开斑点滤波去孤立噪点 → 用默认（非标定基线）方式把视差转成毫米深度。
    # stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.FAST_ACCURACY)
    # stereo.setExtendedDisparity(False)
    # stereo.setSubpixel(True)
    # stereo.setSubpixelFractionalBits(3)
    # stereo.setLeftRightCheck(True)
    # # # RVC2 hardware median filtering requires 3-bit subpixel precision.  7 × 7 中值和斑点滤波
    # # stereo.initialConfig.setMedianFilter(dai.StereoDepthConfig.MedianFilter.KERNEL_7x7)
    # speckle = stereo.initialConfig.postProcessing.speckleFilter
    # speckle.enable = True
    # speckle.speckleRange = 50
    # stereo.setDisparityToDepthUseSpecTranslation(USE_SPEC_BASELINE)
    
    #新版：
    # 双目深度配置
    stereo.setLeftRightCheck(True)
    stereo.setExtendedDisparity(False)
    # 开启5 bit亚像素精度
    stereo.setSubpixel(True)
    stereo.setSubpixelFractionalBits(5)
    # 置信度及左右一致性检查
    stereo.initialConfig.setConfidenceThreshold(55)
    stereo.initialConfig.setLeftRightCheckThreshold(10)
    # 关闭中值滤波
    stereo.initialConfig.setMedianFilter(
        dai.StereoDepthConfig.MedianFilter.MEDIAN_OFF
    )
    # 关闭斑点滤波
    stereo.initialConfig.postProcessing.speckleFilter.enable = False
    # # 开启斑点滤波
    # stereo.initialConfig.postProcessing.speckleFilter.enable = True
    # stereo.initialConfig.postProcessing.speckleFilter.speckleRange = 12
    # 关闭空间滤波
    stereo.initialConfig.postProcessing.spatialFilter.enable = False
    # 关闭时间滤波
    stereo.initialConfig.postProcessing.temporalFilter.enable = False
    # 不进行降采样
    stereo.initialConfig.postProcessing.decimationFilter.decimationFactor = 1
    # 使用标定基线
    stereo.setDisparityToDepthUseSpecTranslation(False)

    sync.setSyncThreshold(timedelta(milliseconds=SYNC_MS))
    sync.setSyncAttempts(-1)
    rgb_out = rgb.requestOutput(size=RGB_SIZE, type=dai.ImgFrame.Type.BGR888p,
                                fps=FPS, enableUndistortion=True)
    left_out = left.requestOutput(size=STEREO_SIZE, fps=FPS)
    right_out = right.requestOutput(size=STEREO_SIZE, fps=FPS)
    left_out.link(stereo.left)
    right_out.link(stereo.right)
    rgb_out.link(stereo.inputAlignTo)
    rgb_out.link(sync.inputs['rgb'])
    stereo.depth.link(sync.inputs['depth_aligned'])
    # Keep whole paired groups together. If overloaded, old groups may drop.
    queue = sync.out.createOutputQueue(maxSize=4, blocking=False)
    return pipeline, queue


def validate_images(rgb, depth):
    width, height = RGB_SIZE
    if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
        raise ValueError(f'Unexpected RGB: {rgb.shape}, {rgb.dtype}')
    if depth.shape != (height, width) or depth.dtype != np.uint16:
        raise ValueError(f'Unexpected depth: {depth.shape}, {depth.dtype}')


def encode_png(img):
    ok, buf = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise IOError('PNG encoding failed')
    return buf.tobytes()


class DatasetWriter:
    def __init__(self, root):
        self.root = Path(root)
        self.image_dir = self.root / 'image'
        self.depth_dir = self.root / 'depth'
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.depth_dir.mkdir(parents=True, exist_ok=True)
        self.session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid4().hex[:8]
        self.count = 0
        path = self.root / 'timestamps.csv'
        if path.exists() and path.stat().st_size:
            with path.open('r', encoding='utf-8-sig', newline='') as f:
                if next(csv.reader(f), None) != list(FIELDS):
                    raise ValueError(f'Existing CSV header differs: {path}')
        self.file = path.open('a', encoding='utf-8', newline='')
        self.csv = csv.DictWriter(self.file, fieldnames=FIELDS)
        if path.stat().st_size == 0:
            self.csv.writeheader()
            self.file.flush()

    def close(self):
        self.file.close()

    def save_intrinsics(self, rgb_frame, depth_frame, dai_version):
        K_rgb = np.asarray(rgb_frame.getTransformation().getIntrinsicMatrix(), dtype=np.float64)
        K_depth = np.asarray(depth_frame.getTransformation().getIntrinsicMatrix(), dtype=np.float64)
        if any(k.shape != (3, 3) or not np.isfinite(k).all() or k[0,0] <= 0 or k[1,1] <= 0
               for k in (K_rgb, K_depth)):
            raise ValueError('Invalid frame intrinsics')
        equal = bool(np.allclose(K_rgb, K_depth, rtol=0, atol=1e-3))
        if not equal:
            raise RuntimeError('RGB and aligned depth intrinsics differ. Check alignment before capture.')
        metadata = dict(session_id=self.session, camera='OAK-D S2 FF / RVC2', depthai_version=dai_version,
                        rgb_sensor_size_wh=list(RGB_SENSOR_SIZE), rgb_frame_type=str(rgb_frame.getType()),
                        rgb_size_wh=list(RGB_SIZE), aligned_depth_size_wh=list(RGB_SIZE),
                        stereo_size_wh=list(STEREO_SIZE), camera_fps=FPS, sync_threshold_ms=SYNC_MS,
                        sync_attempts=-1,
                        depth_unit='mm', depth_invalid=0, depth_dtype='uint16', rgb_dtype='uint8',
                        rgb_undistorted=True, alignment_target='CAM_A', K_rgb=K_rgb.tolist(),
                        K_depth=K_depth.tolist(), intrinsics_equal=equal,
                        stereo_preset='FAST_ACCURACY', subpixel=True, left_right_check=True,
                        extended_disparity=False, disparity_to_depth_use_spec_translation=USE_SPEC_BASELINE)
        path = self.root / f'intrinsics_{self.session}.json'
        path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print('RGB intrinsics:\n', K_rgb, '\nDepth intrinsics:\n', K_depth, flush=True)
        print('Metadata:', path, flush=True)

    def save(self, rgb, depth, meta, received_ms):
        validate_images(rgb, depth)
        if meta['sync_diff_ms'] > SYNC_MS:
            raise ValueError('Refusing to save unsynchronized pair')
        pair_id = str(received_ms)
        suffix = 0
        while True:
            image_path = self.image_dir / f'{pair_id}.png'
            depth_path = self.depth_dir / f'{pair_id}.png'
            if not (image_path.exists() or depth_path.exists()):
                break
            suffix += 1
            pair_id = f'{received_ms}_{suffix}'
        paths = (image_path, depth_path)
        temporary = tuple(p.with_suffix('.png.part') for p in paths)
        try:
            # Encode before writing; imencode preserves uint16 depth and supports
            # Windows Unicode paths when paired with Path.write_bytes.
            encoded = (encode_png(rgb), encode_png(depth))
            for p, data in zip(temporary, encoded):
                p.write_bytes(data)
            for p, target in zip(temporary, paths):
                p.replace(target)
            row = dict(meta, session_id=self.session, pair_id=pair_id,
                       image_path=image_path.relative_to(self.root).as_posix(),
                       depth_path=depth_path.relative_to(self.root).as_posix(),
                       saved_utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'))
            self.csv.writerow(row)
            self.file.flush()
        except BaseException:
            for p in (*temporary, *paths):
                p.unlink(missing_ok=True)
            raise
        self.count += 1
        print(f'Saved {self.count}: {pair_id} | sync {meta["sync_diff_ms"]:.3f} ms | '
              f'valid depth {meta["valid_depth_pct"]:.1f}%', flush=True)


def frame_metadata(rgb_frame, depth_frame, depth):
    rh = timestamp_us(rgb_frame.getTimestamp())
    dh = timestamp_us(depth_frame.getTimestamp())
    rd = timestamp_us(rgb_frame.getTimestampDevice())
    dd = timestamp_us(depth_frame.getTimestampDevice())
    return dict(rgb_host_ts_us=rh, depth_host_ts_us=dh,
                rgb_device_ts_us=rd, depth_device_ts_us=dd,
                sync_diff_ms=abs(rh-dh)/1000.0, device_diff_ms=abs(rd-dd)/1000.0,
                rgb_sequence=int(rgb_frame.getSequenceNum()), depth_sequence=int(depth_frame.getSequenceNum()),
                valid_depth_pct=float(np.count_nonzero(depth) / depth.size * 100))


def preview_image(rgb, depth, meta, fps, count, recording, save_fps):
    # Preview only: saved arrays are never modified.
    rgb_view = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
    depth_view = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_NEAREST)
    # Fixed display range 0-12m, not a numeric depth cutoff for storage.
    gray = np.clip(depth_view.astype(np.float32) * (255.0 / 12000), 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(255 - gray, cv2.COLORMAP_TURBO)
    color[depth_view == 0] = 0
    out = np.hstack((rgb_view, color))
    lines = [f'{"REC" if recording else "PREVIEW"} | Saved: {count} | Receive FPS: {fps:.1f}',
             f'Sync: {meta["sync_diff_ms"]:.3f} ms | Valid depth: {meta["valid_depth_pct"]:.1f}%',
             f'SPACE: save pair | R: record/pause ({save_fps:g} Hz max) | Q/Esc: exit']
    cv2.rectangle(out, (0, 0), (865, 86), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (10, 22 + 27*i), cv2.FONT_HERSHEY_SIMPLEX, .57,
                    (255,255,255), 1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'oakdata')
    parser.add_argument('--save-fps', type=float, default=5.0, help='Maximum continuous save rate (default 5 Hz)')
    parser.add_argument(
        '--max-pairs',
        type=int,
        default=0,
        help='最多保存的 RGB-D 对数；0 表示不限制'
    )
    parser.add_argument('--record', action='store_true', help='Start continuous recording immediately')
    args = parser.parse_args()
    if not 0 < args.save_fps <= FPS:
        parser.error('--save-fps must be greater than zero and at most 25')
    if args.max_pairs < 0:
        parser.error('--max-pairs must be >= 0')
    max_pairs = args.max_pairs
    import depthai as dai
    writer = DatasetWriter(args.output.resolve())
    recording = args.record
    last_saved_ts = None
    last_displayed = None
    last_saved_key = None
    received_times = deque(maxlen=30)
    first = True
    rejected = 0
    try:
        pipeline, queue = build_pipeline(dai)
        with pipeline:
            pipeline.start()
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 480)
            print('Output:', writer.root, '\nSPACE: save pair | R: toggle continuous save | Q/Esc: exit', flush=True)
            while pipeline.isRunning():
                group = queue.tryGet()
                if group is not None:
                    received_ms = time.time_ns() // 1_000_000
                    fr = group['rgb']
                    fd = group['depth_aligned']
                    rgb = fr.getCvFrame()
                    depth = fd.getFrame()
                    validate_images(rgb, depth)
                    meta = frame_metadata(fr, fd, depth)
                    if meta['sync_diff_ms'] <= SYNC_MS:
                        if first:
                            writer.save_intrinsics(fr, fd, dai.__version__)
                            first = False
                        received_times.append(time.perf_counter())
                        span = received_times[-1] - received_times[0]
                        receive_fps = (len(received_times)-1)/span if span > 0 else 0.0
                        # Save only one copy of any frame pair.
                        key = (meta['rgb_device_ts_us'], meta['depth_device_ts_us'], meta['rgb_sequence'], meta['depth_sequence'])
                        ts = meta['rgb_device_ts_us']
                        limit_reached = max_pairs > 0 and writer.count >= max_pairs
                        if recording and limit_reached:
                            recording = False
                            print(f'Reached max pairs ({max_pairs}); recording stopped.', flush=True)
                        if (recording and not limit_reached and key != last_saved_key and
                                (last_saved_ts is None or ts < last_saved_ts or
                                ts - last_saved_ts >= 1_000_000 / args.save_fps - 1)):
                            writer.save(rgb, depth, meta, received_ms)
                            last_saved_ts, last_saved_key = ts, key
                        if max_pairs > 0 and writer.count >= max_pairs:
                            recording = False
                            print(f'Reached max pairs ({max_pairs}); recording stopped.', flush=True)
                        last_displayed = (rgb, depth, meta, key, received_ms)
                        cv2.imshow(WINDOW, preview_image(rgb, depth, meta, receive_fps,
                                                        writer.count, recording, args.save_fps))
                    else:
                        rejected += 1
                # Poll GUI even when the camera has not produced a frame yet.
                keycode = cv2.waitKey(1) & 0xff
                if keycode in (ord('q'), ord('Q'), 27):
                    break
                if keycode in (ord('r'), ord('R')):
                    if (not recording) and max_pairs > 0 and writer.count >= max_pairs:
                        print(f'Reached max pairs ({max_pairs}); cannot start recording.', flush=True)
                    else:
                        recording = not recording
                        last_saved_ts = None
                        print('Recording ON' if recording else 'Recording paused', flush=True)
                if keycode == 32 and last_displayed is not None:
                    if max_pairs > 0 and writer.count >= max_pairs:
                        print(f'Reached max pairs ({max_pairs}); not saving.', flush=True)
                    else:
                        rgb, depth, meta, key, received_ms = last_displayed
                        if key != last_saved_key:
                            writer.save(rgb, depth, meta, received_ms)
                            last_saved_key, last_saved_ts = key, meta['rgb_device_ts_us']
                        else:
                            print('Current pair already saved.', flush=True)
                if not first:
                    try:
                        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
                if group is None:
                    time.sleep(.001)
    except KeyboardInterrupt:
        print('\nStopped by Ctrl+C.', flush=True)
    finally:
        writer.close()
        cv2.destroyAllWindows()
        print(f'Finished. Saved pairs: {writer.count}; rejected by host sync check: {rejected}', flush=True)


if __name__ == '__main__':
    main()
