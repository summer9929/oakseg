#!/usr/bin/env python3

import cv2
import depthai as dai
import time
from datetime import timedelta
FPS = 25.0

RGB_SOCKET = dai.CameraBoardSocket.CAM_A
LEFT_SOCKET = dai.CameraBoardSocket.CAM_B
RIGHT_SOCKET = dai.CameraBoardSocket.CAM_C

class FPSCounter:
    def __init__(self):
        self.frameTimes = []

    def tick(self):
        now = time.time()
        self.frameTimes.append(now)
        self.frameTimes = self.frameTimes[-10:]

    def getFps(self):
        if len(self.frameTimes) <= 1:
            return 0
        return (len(self.frameTimes) - 1) / (self.frameTimes[-1] - self.frameTimes[0])

pipeline = dai.Pipeline()

platform = pipeline.getDefaultDevice().getPlatform()

# Define sources and outputs
camRgb = pipeline.create(dai.node.Camera).build(RGB_SOCKET)
left = pipeline.create(dai.node.Camera).build(LEFT_SOCKET)
right = pipeline.create(dai.node.Camera).build(RIGHT_SOCKET)
stereo = pipeline.create(dai.node.StereoDepth)
sync = pipeline.create(dai.node.Sync)
if platform == dai.Platform.RVC4:
    align = pipeline.create(dai.node.ImageAlign)

stereo.setExtendedDisparity(True)
sync.setSyncThreshold(timedelta(seconds=1/(2*FPS)))

rgbOut = camRgb.requestOutput(size = (1280, 960), fps = FPS, enableUndistortion=True)
leftOut = left.requestOutput(size = (640, 400), fps = FPS)
rightOut = right.requestOutput(size = (640, 400), fps = FPS)

# Linking
rgbOut.link(sync.inputs["rgb"])
leftOut.link(stereo.left)
rightOut.link(stereo.right)
if platform == dai.Platform.RVC4:
    stereo.depth.link(align.input)
    rgbOut.link(align.inputAlignTo)
    align.outputAligned.link(sync.inputs["depth_aligned"])
else:
    stereo.depth.link(sync.inputs["depth_aligned"])
    rgbOut.link(stereo.inputAlignTo)

queue = sync.out.createOutputQueue()

# Side-by-side preview only; preserve the original RGB-D pipeline.
windowName = "Aligned Depth (Left) | RGB (Right)"


def to_bgr(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def draw_label(image, label):
    cv2.putText(image, label, (12, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.85, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, label, (12, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.85, (255, 255, 255), 2, cv2.LINE_AA)


try:
    with pipeline:
        pipeline.start()
        cv2.namedWindow(windowName, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(windowName, 1280, 480)

        fpsCounter = FPSCounter()
        last_sizes = None
        while True:
            messageGroup = queue.get()
            fpsCounter.tick()
            assert isinstance(messageGroup, dai.MessageGroup)
            frameRgb = messageGroup["rgb"]
            frameDepth = messageGroup["depth_aligned"]
            assert isinstance(frameRgb, dai.ImgFrame)
            assert isinstance(frameDepth, dai.ImgFrame)

            # Read actual frame sizes, before any display-only resizing.
            rgb = to_bgr(frameRgb.getCvFrame())
            depth_raw = frameDepth.getFrame()
            rgb_h, rgb_w = rgb.shape[:2]
            depth_h, depth_w = depth_raw.shape[:2]
            depth_preview = to_bgr(
                dai.utility.colorizeDepthFrame(frameDepth).getCvFrame()
            )

            # Resize only the colorized preview if dimensions differ.
            # Never modify or resize the original metric depth array.
            if depth_preview.shape[:2] != (rgb_h, rgb_w):
                depth_preview = cv2.resize(depth_preview, (rgb_w, rgb_h),
                                           interpolation=cv2.INTER_NEAREST)

            depth_panel = depth_preview.copy()
            rgb_panel = rgb.copy()
            draw_label(depth_panel, f"Aligned Depth: {depth_w} x {depth_h}")
            draw_label(rgb_panel, f"RGB: {rgb_w} x {rgb_h} | FPS: {fpsCounter.getFps():.2f}")
            preview = cv2.hconcat([depth_panel, rgb_panel])
            sizes = (rgb_w, rgb_h, depth_w, depth_h, preview.shape[1], preview.shape[0])
            if sizes != last_sizes:
                print(f"RGB frame: {rgb_w} x {rgb_h}", flush=True)
                print(f"Aligned depth frame: {depth_w} x {depth_h} | dtype: {depth_raw.dtype}", flush=True)
                print(f"Stereo input requested (each): 640 x 400", flush=True)
                print(f"Combined preview: {preview.shape[1]} x {preview.shape[0]}", flush=True)
                if (depth_w, depth_h) != (rgb_w, rgb_h):
                    print("WARNING: Frame sizes differ; only the preview was resized. Verify RGB-D alignment before pixel-wise processing.", flush=True)
                last_sizes = sizes

            cv2.imshow(windowName, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
finally:
    cv2.destroyAllWindows()