#!/usr/bin/env python3

import cv2
import numpy as np
import argparse
import depthai as dai
import time
from datetime import timedelta
FPS = 25.0
parser = argparse.ArgumentParser(description="RGB-D interactive Z-depth measurement")
parser.add_argument("--reference-m", type=float, default=None, help="Known optical-axis target depth, in meters")
parser.add_argument("--samples", type=int, default=100, help="Number of consecutive received frames per measurement")
args = parser.parse_args()
if args.samples < 2 or (args.reference_m is not None and (not np.isfinite(args.reference_m) or args.reference_m <= 0)):
    parser.error("Use --samples >= 2 and a finite positive --reference-m")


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

# stereo.setExtendedDisparity(True)
stereo.setExtendedDisparity(False)
stereo.setSubpixel(True)
stereo.setSubpixelFractionalBits(5)
sync.setSyncThreshold(timedelta(seconds=1/(2*FPS)))


# stereo.setExtendedDisparity(True)
# # 开启斑点滤波
# stereo.initialConfig.postProcessing.speckleFilter.enable = True
# # 设置斑点搜索范围
# stereo.initialConfig.postProcessing.speckleFilter.speckleRange = 18
# sync.setSyncThreshold(timedelta(seconds=1/(2*FPS)))

rgbOut = camRgb.requestOutput(size = (1280, 960), fps = FPS, enableUndistortion=True)
# leftOut = left.requestOutput(size = (640, 400), fps = FPS)
# rightOut = right.requestOutput(size = (640, 400), fps = FPS)
leftOut = left.requestOutput(size = (1280, 800), fps = FPS)
rightOut = right.requestOutput(size = (1280, 800), fps = FPS)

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

# Fixed-size display only; measurements always use native RAW16 depth.
WINDOW = "OAK-D-S2 | Aligned Depth (Left) | RGB (Right)"
PANEL_W, PANEL_H = 640, 480
FOOTER_H = 82
ROI_RADIUS = 5  # 11 x 11 native depth pixels, clipped at image edges
MIN_VALID = 0.5  # example quality threshold, not a device specification
state = {"point": None, "shape": None, "same_size": False,
         "sampling": False, "values": [], "ratios": [], "result": None}


def to_bgr(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def panel_view(image):
    # Preserve aspect ratio, letterbox if needed. Return image and geometry.
    h, w = image.shape[:2]
    scale = min(PANEL_W / w, PANEL_H / h)
    dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
    ox, oy = (PANEL_W - dw) // 2, (PANEL_H - dh) // 2
    canvas = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    canvas[oy:oy+dh, ox:ox+dw] = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_NEAREST)
    return canvas, (ox, oy, dw, dh, w, h)


def display_to_pixel(x, y, geom):
    ox, oy, dw, dh, w, h = geom
    if not (ox <= x < ox + dw and oy <= y < oy + dh):
        return None
    return min(w-1, int((x-ox+0.5)*w/dw)), min(h-1, int((y-oy+0.5)*h/dh))


def pixel_to_display(u, v, geom):
    ox, oy, dw, dh, w, h = geom
    return ox + int((u+0.5)*dw/w), oy + int((v+0.5)*dh/h)


def on_mouse(event, x, y, flags, userdata):
    if event != cv2.EVENT_LBUTTONDOWN or state["shape"] is None or state["sampling"]:
        return
    if not (0 <= x < 2*PANEL_W and 0 <= y < PANEL_H):
        return
    if x >= PANEL_W and not state["same_size"]:
        print("RGB click disabled: frame sizes differ. Click depth panel.", flush=True)
        return
    # Both panels have the same native geometry only when the sizes match.
    point = display_to_pixel(x % PANEL_W, y, state["depth_geom"])
    if point is not None:
        state["point"] = point
        state["result"] = None
        print(f"Selected native depth pixel: {point}", flush=True)


def measure(depth, point):
    u, v = point
    h, w = depth.shape[:2]
    x0, x1 = max(0, u-ROI_RADIUS), min(w, u+ROI_RADIUS+1)
    y0, y1 = max(0, v-ROI_RADIUS), min(h, v+ROI_RADIUS+1)
    roi = depth[y0:y1, x0:x1]
    valid = roi[np.isfinite(roi) & (roi > 0)]
    ratio = valid.size / roi.size
    median = float(np.median(valid))/1000.0 if valid.size else None
    raw = float(depth[v,u])/1000.0 if np.isfinite(depth[v,u]) and depth[v,u] > 0 else None
    return raw, median, ratio, (x0,y0,x1-1,y1-1)


def label(image, text, xy, scale=0.55, color=(255,255,255)):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def mark(panel, point, bounds, geom):
    center = pixel_to_display(*point, geom)
    a = pixel_to_display(bounds[0], bounds[1], geom)
    b = pixel_to_display(bounds[2], bounds[3], geom)
    cv2.rectangle(panel, a, b, (255,255,255), 1)
    cv2.drawMarker(panel, center, (0,0,255), cv2.MARKER_CROSS, 15, 1)


def fmt(value):
    return "INVALID" if value is None else f"{value:.3f} m"


def finish_sampling():
    vals = np.asarray(state["values"], dtype=float)
    good = vals[np.isfinite(vals)]
    n = vals.size
    print("\n--- Z-depth test ---", flush=True)
    print(f"Pixel: {state['point']} | Frames accepted: {good.size}/{n} | Mean valid pixels: {np.mean(state['ratios'])*100:.1f}%")
    if good.size == 0:
        state["result"] = "No accepted depth frames"
        print(state["result"], flush=True)
        return
    mean = float(np.mean(good))
    sd = float(np.std(good, ddof=1)) if good.size > 1 else float('nan')
    result = f"Mean Z: {mean:.3f} m | SD: {sd*1000:.1f} mm | Accepted: {good.size}/{n}"
    print(result)
    if args.reference_m is not None:
        err = good - args.reference_m
        bias = float(np.mean(err))
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        print(f"Reference: {args.reference_m:.3f} m | Bias: {bias*1000:+.1f} mm | MAE: {mae*1000:.1f} mm | RMSE: {rmse*1000:.1f} mm")
        print(f"Relative absolute bias: {abs(bias)/args.reference_m*100:.2f}%")
        result += f" | MAE: {mae*1000:.1f} mm"
    else:
        print("No reference supplied; this test reports repeatability only.")
    state["result"] = result
    print("--------------------\n", flush=True)


try:
    with pipeline:
        pipeline.start()
        # Fixed display geometry avoids ambiguous mouse mapping on resize.
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, on_mouse)
        fpsCounter = FPSCounter()
        last_sizes = None
        print("Click target | S: sample | R: reset/cancel | Q/Esc: quit", flush=True)
        while True:
            group = queue.get()
            fpsCounter.tick()
            frameRgb = group["rgb"]
            frameDepth = group["depth_aligned"]
            rgb = to_bgr(frameRgb.getCvFrame())
            depth = frameDepth.getFrame()
            if depth.ndim != 2 or depth.dtype != np.uint16:
                raise RuntimeError(f"Expected RAW16 depth in mm; got {depth.shape}, {depth.dtype}")
            color = to_bgr(dai.utility.colorizeDepthFrame(frameDepth).getCvFrame())
            dh, dw = depth.shape
            rh, rw = rgb.shape[:2]
            if color.shape[:2] != depth.shape:
                color = cv2.resize(color, (dw,dh), interpolation=cv2.INTER_NEAREST)
            dp, dg = panel_view(color)
            rp, rg = panel_view(rgb)
            sizes = (dw,dh,rw,rh)
            if sizes != last_sizes:
                print(f"Aligned depth: {dw} x {dh} ({depth.dtype}, mm); RGB: {rw} x {rh}; stereo requested: 640 x 400 each", flush=True)
                if (dw,dh) != (rw,rh):
                    print("WARNING: size mismatch. RGB click/crosshair disabled; depth-only measurement remains available.", flush=True)
                state.update(point=None, sampling=False, result=None)
                last_sizes = sizes
            state.update(shape=depth.shape, same_size=(dw,dh)==(rw,rh), depth_geom=dg)
            label(dp, f"Depth: {dw} x {dh}", (10,23))
            label(rp, f"RGB: {rw} x {rh} | FPS: {fpsCounter.getFps():.1f}", (10,23))
            footer = np.zeros((FOOTER_H, PANEL_W*2, 3), dtype=np.uint8)
            point = state["point"]
            if point is not None:
                raw, median, ratio, bounds = measure(depth, point)
                mark(dp, point, bounds, dg)
                if state["same_size"]:
                    mark(rp, point, bounds, rg)
                ok = median is not None and ratio >= MIN_VALID
                text = f"Pixel (u,v): {point} | Pixel Z: {fmt(raw)} | ROI Z: {fmt(median)} | Valid: {ratio*100:.1f}%"
                label(footer, text, (10,23), 0.57, (130,240,130) if ok else (0,180,255))
                if state["sampling"]:
                    state["values"].append(median if ok else np.nan)
                    state["ratios"].append(ratio)
                    if len(state["values"]) >= args.samples:
                        state["sampling"] = False
                        finish_sampling()
                status = (f"Sampling {len(state['values'])}/{args.samples} frames (ROI valid >= 50%)" if state["sampling"] else state["result"] or "ROI: 11 x 11 native pixels; orange = low validity")
            else:
                label(footer, "Click a target to measure its Z depth (meters)", (10,23))
                status = "No point selected"
            label(footer, status, (10,47), 0.53)
            ref = f" | Reference Z: {args.reference_m:.3f} m" if args.reference_m is not None else " | No reference"
            label(footer, "S: sample | R: reset/cancel | Q/Esc: quit" + ref, (10,72), 0.5)
            cv2.imshow(WINDOW, cv2.vconcat([cv2.hconcat([dp,rp]),footer]))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'),ord('Q'),27):
                break
            if key in (ord('r'),ord('R')):
                state.update(point=None, sampling=False, values=[], ratios=[], result=None)
            if key in (ord('s'),ord('S')) and state["point"] is not None and not state["sampling"]:
                state.update(sampling=True, values=[], ratios=[], result=None)
                print(f"Sampling {args.samples} received frames. Keep camera and target stationary.", flush=True)
finally:
    cv2.destroyAllWindows()
