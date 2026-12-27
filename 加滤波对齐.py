#!/usr/bin/env python3
import cv2
import depthai as dai
import time
import random
import numpy as np
from datetime import timedelta

FPS = 25.0
RGB_SIZE = (1280, 960)
DEPTH_SIZE = (1280, 800)
DISPLAY_SIZE = (640, 480)

RGB_SOCKET = dai.CameraBoardSocket.CAM_A
LEFT_SOCKET = dai.CameraBoardSocket.CAM_B
RIGHT_SOCKET = dai.CameraBoardSocket.CAM_C

class FPSCounter:
    def __init__(self):
        self.frameTimes = []
    def tick(self):
        self.frameTimes.append(time.time())
        self.frameTimes = self.frameTimes[-10:]
    def getFps(self):
        if len(self.frameTimes) <= 1:
            return 0
        return (len(self.frameTimes) - 1) / (self.frameTimes[-1] - self.frameTimes[0])

def getRandomMedianFilterParams():
    return random.choice([
        dai.node.ImageFilters.MedianFilterParams.MEDIAN_OFF,
        dai.node.ImageFilters.MedianFilterParams.KERNEL_3x3,
        dai.node.ImageFilters.MedianFilterParams.KERNEL_5x5,
    ])

def getRandomTemporalFilterParams():
    params = dai.node.ImageFilters.TemporalFilterParams()
    params.enable = random.choice([True, False])
    params.persistencyMode = random.choice([
        dai.filters.params.TemporalFilter.PersistencyMode.PERSISTENCY_OFF,
        dai.filters.params.TemporalFilter.PersistencyMode.VALID_2_IN_LAST_4,
        dai.filters.params.TemporalFilter.PersistencyMode.VALID_1_IN_LAST_2,
        dai.filters.params.TemporalFilter.PersistencyMode.VALID_1_IN_LAST_8,
        dai.filters.params.TemporalFilter.PersistencyMode.PERSISTENCY_INDEFINITELY,
    ])
    params.alpha = random.uniform(0.3, 0.9)
    return params

def getRandomSpeckleFilterParams():
    params = dai.node.ImageFilters.SpeckleFilterParams()
    params.enable = random.choice([True, False])
    return params

def getRandomSpatialFilterParams():
    params = dai.node.ImageFilters.SpatialFilterParams()
    params.enable = random.choice([True, False])
    return params


pipeline = dai.Pipeline()

camRgb = pipeline.create(dai.node.Camera).build(RGB_SOCKET)
left  = pipeline.create(dai.node.Camera).build(LEFT_SOCKET)
right = pipeline.create(dai.node.Camera).build(RIGHT_SOCKET)

stereo = pipeline.create(dai.node.StereoDepth)
stereo.setExtendedDisparity(True)

sync = pipeline.create(dai.node.Sync)
sync.setSyncThreshold(timedelta(seconds=1/(2*FPS)))

align = pipeline.create(dai.node.ImageAlign)

# 主机端滤波器
filterPipeline = pipeline.create(dai.node.ImageFilters)
filterPipeline.setRunOnHost(True)

# 输出请求
rgbOut   = camRgb.requestOutput(size=RGB_SIZE, fps=FPS, enableUndistortion=True)
leftOut  = left.requestOutput(size=DEPTH_SIZE, fps=FPS)
rightOut = right.requestOutput(size=DEPTH_SIZE, fps=FPS)

# ---------- 连接（v3：无 XLinkIn）----------
leftOut.link(stereo.left)
rightOut.link(stereo.right)

rgbOut.link(sync.inputs["rgb"])
rgbOut.link(align.inputAlignTo)

# StereoDepth.depth → ImageFilters（主机滤波）
filterPipeline.build(stereo.depth)

# 关键修正：ImageFilters.output 直接链接到 ImageAlign.input
filterPipeline.output.link(align.input)

# 对齐后的深度 → Sync
align.outputAligned.link(sync.inputs["depth_aligned"])

# 队列
syncQueue = sync.out.createOutputQueue()
filterOutQueue = filterPipeline.output.createOutputQueue()   # 仅用于触发数据流
filterConfigQueue = filterPipeline.inputConfig.createInputQueue()

# 初始化滤波参数
filterFactories = [
    getRandomSpeckleFilterParams,
    getRandomTemporalFilterParams,
    getRandomSpatialFilterParams,
    getRandomMedianFilterParams,
]
filterPipeline.initialConfig.filterIndices = []
filterPipeline.initialConfig.filterParams = [f() for f in filterFactories]

rgbWeight = 0.4
depthWeight = 0.6

def updateBlendWeights(percentRgb):
    global rgbWeight, depthWeight
    rgbWeight = float(percentRgb) / 100.0
    depthWeight = 1.0 - rgbWeight


with pipeline:
    pipeline.start()

    windowName = "RGB-D Filtered Aligned"
    cv2.namedWindow(windowName, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(windowName, *DISPLAY_SIZE)
    cv2.createTrackbar("RGB Weight %", windowName, int(rgbWeight*100), 100, updateBlendWeights)

    fpsCounter = FPSCounter()
    tSwitch = time.time()

    while True:
        # 不再需要手动发送 filtered_depth，v3 自动桥接
        try:
            messageGroup = syncQueue.get()
        except Exception:
            continue

        fpsCounter.tick()

        frameRgb = messageGroup["rgb"]
        frameDepthAligned = messageGroup["depth_aligned"]

        if frameRgb is None or frameDepthAligned is None:
            continue

        cvFrame = frameRgb.getCvFrame()
        if len(cvFrame.shape) == 2:
            cvFrame = cv2.cvtColor(cvFrame, cv2.COLOR_GRAY2BGR)

        alignedDepthColorized = dai.utility.colorizeDepthFrame(frameDepthAligned).getCvFrame()
        if alignedDepthColorized.shape[:2] != cvFrame.shape[:2]:
            alignedDepthColorized = cv2.resize(
                alignedDepthColorized, (cvFrame.shape[1], cvFrame.shape[0])
            )

        blended = cv2.addWeighted(cvFrame, rgbWeight, alignedDepthColorized, depthWeight, 0)
        cv2.putText(blended, f"FPS: {fpsCounter.getFps():.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        displayFrame = cv2.resize(blended, DISPLAY_SIZE)
        cv2.imshow(windowName, displayFrame)

        # 每秒随机切换滤波器参数
        if time.time() - tSwitch > 3.0:
            index = random.randint(0, len(filterFactories) - 1)
            new_params = filterFactories[index]()
            config = dai.ImageFiltersConfig().updateFilterAtIndex(index, new_params)
            filterConfigQueue.send(config)
            tSwitch = time.time()
            print(f"[Filter] index {index} -> {new_params}")

        if cv2.waitKey(1) == ord("q"):
            break

cv2.destroyAllWindows()