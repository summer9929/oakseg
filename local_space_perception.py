"""在去畸变 RGB 上量取道路，采用后轴中心地面投影为原点的 FLU 车体系，单位米。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntEnum
import json
import math
from pathlib import Path

import numpy as np

from geometry import camera_to_vehicle, installation_rotation, pixels_to_camera


DEFAULT_EXTRINSICS = Path(__file__).with_name('camera_extrinsics.json')
ROAD_STEP_M = .05
MAX_DEPTH_M = 20.


@dataclass(frozen=True)
class CameraExtrinsics:
    """固定安装外参。t_vc_m 是光心在后轴系的位置，front_offset_m 是后轴至车头的纵向距离。"""

    R_vc: np.ndarray
    t_vc_m: np.ndarray
    camera_frame: str
    vehicle_reference_origin: str
    camera_installation: str
    calibration_status: str
    front_offset_m: float

    def __post_init__(self):
        _finite_scalar(self.front_offset_m, 'front_offset_m')
        if self.front_offset_m < 0:
            raise ValueError('后轴至车头的纵向距离不能为负数')
        if self.camera_frame not in ('physical_rgb', 'rectified_rgb'):
            raise ValueError('camera_frame 应为 physical_rgb 或 rectified_rgb')
        if self.calibration_status not in ('calibrated', 'uncalibrated', 'nominal_unverified'):
            raise ValueError('calibration_status 应为 calibrated、uncalibrated 或 nominal_unverified')
        for description in (self.vehicle_reference_origin, self.camera_installation):
            if not isinstance(description, str) or not description.strip():
                raise ValueError('车体参考原点与安装位置均需要文字说明')
        if np.shape(self.R_vc) != (3, 3):
            raise ValueError('R_vc 必须是 3×3 旋转矩阵')
        if np.shape(self.t_vc_m) != (3,):
            raise ValueError('t_vc_m 必须是三个米制分量')
        # 复用几何模块的有限性、正交性及行列式检查。
        camera_to_vehicle([], self.R_vc, self.t_vc_m)
        for name in ('R_vc', 't_vc_m'):
            matrix = np.array(getattr(self, name), dtype=np.float64, copy=True)
            matrix.setflags(write=False)
            object.__setattr__(self, name, matrix)

    @property
    def calibrated(self):
        return self.calibration_status == 'calibrated'

    def for_rectified_rgb(self, rectified_to_physical_m=None) -> CameraExtrinsics:
        """复合 虚拟 RGB → 物理 CAM_A → 车体。输入齐次矩阵的平移单位为米。"""
        if self.camera_frame == 'rectified_rgb':
            if rectified_to_physical_m is not None:
                raise ValueError('外参已经针对去畸变 RGB，不能重复叠加帧变换')
            return self
        transform = np.asarray(rectified_to_physical_m)
        if (transform.shape != (4, 4) or transform.dtype.kind not in 'iuf'
                or not np.array_equal(transform[3], [0, 0, 0, 1])):
            raise ValueError('物理 RGB 外参需要虚拟 RGB 到物理 RGB 的 4×4 米制齐次矩阵')
        rotation, translation = transform[:3, :3], transform[:3, 3]
        camera_to_vehicle([], rotation, translation)
        return replace(self, camera_frame='rectified_rgb', R_vc=self.R_vc @ rotation,
                       t_vc_m=self.R_vc @ translation + self.t_vc_m)


def load_extrinsics(path=DEFAULT_EXTRINSICS, *, camera_height_m=None) -> CameraExtrinsics:
    """安装角生成旋转矩阵。命令行高度仅覆盖 JSON 的安装 tz，不改变逐帧拟合的地面。"""
    with Path(path).open(encoding='utf-8-sig') as source:
        data = json.load(source)
    if not isinstance(data, dict) or data.get('schema_version') != 2 or data.get('translation_unit') != 'm':
        raise ValueError('外参配置须使用 schema_version 2，t_vc_m 的单位须为 m')
    angles = data.get('installation_angles_deg')
    if not isinstance(angles, dict) or 'R_vc' in data:
        raise ValueError('请仅用 installation_angles_deg 配置安装角，移除手写的 R_vc')
    try:
        rotation = installation_rotation(angles['roll'], angles['pitch'], angles['yaw'])
        translation = data['t_vc_m']
        if camera_height_m is not None:
            _finite_scalar(camera_height_m, 'camera_height_m')
            if camera_height_m <= 0:
                raise ValueError('相机安装高度须为正数')
            translation[2] = camera_height_m
        return CameraExtrinsics(rotation, translation, data['camera_frame'],
                                data['vehicle_reference_origin'], data['camera_installation'],
                                data['calibration_status'], data['front_offset_m'])
    except KeyError as error:
        raise ValueError(f'外参配置缺少 {error.args[0]}') from error


def _finite_scalar(value, name):
    scalar = np.asarray(value)
    if scalar.ndim or scalar.dtype.kind not in 'iuf' or not np.isfinite(scalar):
        raise ValueError(f'{name} 应为有限实数')


@dataclass(frozen=True)
class DepthRange:
    """RGB 光轴有效深度（含端点）。默认保留 1 至 20000 毫米。"""

    min_depth_m: float = 0.001
    max_depth_m: float = MAX_DEPTH_M

    def __post_init__(self):
        _finite_scalar(self.min_depth_m, 'min_depth_m')
        _finite_scalar(self.max_depth_m, 'max_depth_m')
        if not 0 < self.min_depth_m < self.max_depth_m <= MAX_DEPTH_M:
            raise ValueError(f'有效测距范围应满足 0 < min_depth_m < max_depth_m ≤ {MAX_DEPTH_M:g}')
        # 转到最近的毫米读数，再用原始米制比较决定是否纳入该读数。
        # 直接 ceil(min_m * 1000) 会受乘法舍入影响，可能误删恰在边界的毫米值。
        low = round(float(self.min_depth_m) * 1000)
        high = round(float(self.max_depth_m) * 1000)
        object.__setattr__(self, '_min_mm', low + int(np.float64(low / 1000) < self.min_depth_m))
        object.__setattr__(self, '_max_mm', high - int(np.float64(high / 1000) > self.max_depth_m))

    def valid(self, depth_mm):
        if depth_mm.dtype != np.uint16:
            raise ValueError('深度必须为 uint16 毫米值')
        return (depth_mm >= self._min_mm) & (depth_mm <= self._max_mm)


@dataclass(frozen=True)
class PixelObservations:
    """同一序号对应同一像素。语义与深度有效性独立，无空间观测时 XYZ 为 NaN。"""

    u: np.ndarray
    v: np.ndarray
    labels: np.ndarray
    depth_mm: np.ndarray
    valid_depth: np.ndarray
    camera_xyz_m: np.ndarray
    vehicle_xyz_m: np.ndarray
    calibration_status: str


def _measurement_grids(mask, rgb_z_mm, extrinsics):
    mask, rgb_z_mm = np.asarray(mask), np.asarray(rgb_z_mm)
    if mask.ndim != 2 or mask.shape != rgb_z_mm.shape or not mask.size:
        raise ValueError('掩码和深度图应为相同尺寸的非空二维网格')
    if mask.dtype != np.uint8 or rgb_z_mm.dtype != np.uint16:
        raise ValueError('需要 uint8 分割掩码及 uint16 RGB 光轴毫米深度图')
    if extrinsics.camera_frame != 'rectified_rgb':
        raise ValueError('反投影需要当前去畸变 RGB 帧对应的安装外参')
    return mask, rgb_z_mm


def project_pixels(mask, rgb_z_mm, K, extrinsics, u, v,
                   depth_range=DepthRange()) -> PixelObservations:
    """在原始分割和深度网格中按 (u, v) 顺序取样，仅反投影有观测的请求像素。"""
    mask, rgb_z_mm = _measurement_grids(mask, rgb_z_mm, extrinsics)

    u, v = np.asarray(u), np.asarray(v)
    if u.ndim != 1 or u.shape != v.shape:
        raise ValueError('u 和 v 必须是等长的一维整数像素坐标')
    for indices, limit in ((u, mask.shape[1]), (v, mask.shape[0])):
        if indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= limit):
            raise ValueError('请求的像素坐标应为网格内的整数')
    labels, depth = mask[v, u], rgb_z_mm[v, u]
    if np.any(labels > 1):
        raise ValueError('测量像素的分割类别必须为 0 或 1')
    valid = depth_range.valid(depth)
    observed_camera = pixels_to_camera(u[valid], v[valid], depth[valid], K)
    camera = np.full((len(u), 3), np.nan, dtype=np.float32)
    vehicle = np.full_like(camera, np.nan)
    camera[valid] = observed_camera
    vehicle[valid] = camera_to_vehicle(observed_camera, extrinsics.R_vc, extrinsics.t_vc_m)
    return PixelObservations(u, v, labels, depth, valid, camera, vehicle,
                             extrinsics.calibration_status)


class RegionState(IntEnum):
    UNKNOWN = -1
    OUTSIDE = 0
    INSIDE = 1


@dataclass(frozen=True)
class RegionMembership:
    """与 PixelObservations 的像素顺序一致，两组结果各自保存三态。"""

    roi: np.ndarray
    corridor: np.ndarray


@dataclass(frozen=True)
class SpatialROI:
    """内部前向范围始终使用后轴 Xv，安全余量为单侧。"""

    vehicle_width_m: float
    safety_margin_m: float
    roi_x_min_m: float = 0.
    roi_x_max_m: float = 10.
    roi_width_m: float = 12.

    @classmethod
    def from_front(cls, vehicle_width_m, safety_margin_m, front_offset_m, x_min_m, x_max_m, width_m):
        """仅在配置入口将车头前方的道路搜索范围平移到后轴系。"""
        if x_min_m < 0:
            raise ValueError('道路 ROI 起点不能位于车头后方')
        return cls(vehicle_width_m, safety_margin_m,
                   front_offset_m + x_min_m, front_offset_m + x_max_m, width_m)

    def __post_init__(self):
        for name in ('vehicle_width_m', 'safety_margin_m', 'roi_x_min_m', 'roi_x_max_m', 'roi_width_m'):
            _finite_scalar(getattr(self, name), name)
        if min(self.vehicle_width_m, self.roi_width_m) <= 0:
            raise ValueError('车宽和 ROI 总宽度均须为正')
        if self.safety_margin_m < 0:
            raise ValueError('单侧安全余量不能为负')
        if not 0 <= self.roi_x_min_m < self.roi_x_max_m:
            raise ValueError('ROI 前向范围应满足 0 <= roi_x_min_m < roi_x_max_m')
        if (self.corridor_width_m > self.roi_width_m and
                not np.isclose(self.corridor_width_m, self.roi_width_m, atol=0., rtol=1e-12)):
            raise ValueError('ROI 总宽度不足以覆盖车宽加两侧安全余量')

    @property
    def corridor_width_m(self):
        return self.vehicle_width_m + 2 * self.safety_margin_m

    @property
    def corridor_y_bounds_m(self) -> tuple[float, float]:
        half_width_m = self.corridor_width_m / 2
        return -half_width_m, half_width_m

    def contains_vehicle_points(self, vehicle_xyz_m):
        """输入已观测的车体坐标，返回整体 ROI 和中心走廊的布尔掩码。"""
        forward, lateral = vehicle_xyz_m[:, :2].T
        lateral = np.abs(lateral)
        inside = ((forward >= self.roi_x_min_m) & (forward <= self.roi_x_max_m)
                  & (lateral <= self.roi_width_m / 2))
        return inside, inside & (lateral <= self.corridor_y_bounds_m[1])

    def classify(self, observations: PixelObservations) -> RegionMembership:
        """按车体前向和横向坐标筛选，缺测保持 UNKNOWN，垂向坐标不限。"""
        inside, corridor = self.contains_vehicle_points(observations.vehicle_xyz_m)
        roi_state = inside.astype(np.int8)
        corridor_state = corridor.astype(np.int8)
        roi_state[~observations.valid_depth] = RegionState.UNKNOWN
        corridor_state[~observations.valid_depth] = RegionState.UNKNOWN
        return RegionMembership(roi_state, corridor_state)


@dataclass(frozen=True)
class CorridorObservations:
    """走廊内的有效观测及类别计数，范围取决于调用方提供的已投影点集。"""

    points: PixelObservations
    passable_point_count: int
    candidate_nonpassable_point_count: int

    @property
    def valid_point_count(self) -> int:
        return self.points.u.size


def extract_driving_corridor(observations: PixelObservations, roi: SpatialROI) -> CorridorObservations:
    """从已投影点集中保留车头走廊内有效点及其原始像素、类别、深度和坐标。"""
    _, in_corridor = roi.contains_vehicle_points(observations.vehicle_xyz_m)
    keep = in_corridor & observations.valid_depth
    points = PixelObservations(
        u=observations.u[keep],
        v=observations.v[keep],
        labels=observations.labels[keep],
        depth_mm=observations.depth_mm[keep],
        valid_depth=observations.valid_depth[keep],
        camera_xyz_m=observations.camera_xyz_m[keep],
        vehicle_xyz_m=observations.vehicle_xyz_m[keep],
        calibration_status=observations.calibration_status,
    )
    passable_count = int(np.count_nonzero(points.labels == 1))
    return CorridorObservations(points, passable_count, points.u.size - passable_count)


@dataclass(frozen=True)
class NonpassableConfig:
    """RGB 网格上的邻域尺度及米制调试阈值。候选本身不计支持票。"""

    depth_neighbor_size: int = 7
    neighbor_stride_px: int = 3
    min_depth_neighbor_support: int = 2
    min_nonpassable_support: int = 1
    depth_consistency_threshold_m: float = .025
    depth_noise_m_per_m2: float = .002
    max_neighbor_distance_m: float = .10

    def __post_init__(self):
        for name in ('depth_neighbor_size', 'neighbor_stride_px',
                     'min_depth_neighbor_support', 'min_nonpassable_support'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f'{name} 应为整数')
        radius = int(self.depth_neighbor_size) // 2
        if radius < 1 or self.depth_neighbor_size % 2 != 1:
            raise ValueError('depth_neighbor_size 应为不小于 3 的奇数')
        if not 1 <= self.neighbor_stride_px <= radius:
            raise ValueError('neighbor_stride_px 应在 1 到邻域半径之间')
        grid_count = (2 * (radius // int(self.neighbor_stride_px)) + 1) ** 2 - 1
        if not 1 <= self.min_depth_neighbor_support <= grid_count:
            raise ValueError('min_depth_neighbor_support 超出稀疏几何邻点数量')
        semantic_count = grid_count + (8 if self.neighbor_stride_px > 1 else 0)
        if not 0 <= self.min_nonpassable_support <= semantic_count:
            raise ValueError('min_nonpassable_support 超出可用语义邻点数量')
        for name in ('depth_consistency_threshold_m', 'depth_noise_m_per_m2',
                     'max_neighbor_distance_m'):
            value = getattr(self, name)
            _finite_scalar(value, name)
            if value < 0:
                raise ValueError(f'{name} 不能为负数')


def _supported_nonpassable(mask, rgb_z_mm, K, u, v, camera_xyz_m, config):
    """对一批已位于走廊内的有效候选点检验局部观测支持，返回同序布尔数组。

    几何证据采用中心以外的间隔网格，以减弱配准深度像素间的相关性。
    语义另可使用紧邻像素，避免远侧稀疏样本的标签抹掉小块非通行区域。
    """
    height, width = mask.shape
    intrinsic = np.asarray(K)
    fx, skew = float(intrinsic[0, 0]), float(intrinsic[0, 1])
    fy = float(intrinsic[1, 1])
    x, y, z = camera_xyz_m.T
    ray_x, ray_y = x / z, y / z

    def consistent_neighbors(du, dv, pending, *, semantic_only=False):
        # 只统计落入图像的实际邻点；不对边界做复制填充。
        inside = pending & (u >= -du) & (u < width - du) & (v >= -dv) & (v < height - dv)
        idx = np.flatnonzero(inside)
        nu, nv = u[idx] + du, v[idx] + dv
        if semantic_only:
            keep = mask[nv, nu] == 0
            idx, nu, nv = idx[keep], nu[keep], nv[keep]
        raw = rgb_z_mm[nv, nu]
        neighbor_z = raw.astype(np.float32) / 1000.
        local_z = np.minimum(z[idx], neighbor_z)
        z_limit = config.depth_consistency_threshold_m + config.depth_noise_m_per_m2 * local_z**2
        dz = neighbor_z - z[idx]
        # 两条完整针孔射线的方向差只依赖像素偏移。直接求 ΔPc，刚体变换保持三维距离。
        dy_ray = dv / fy
        dx_ray = (du - skew * dy_ray) / fx
        dx = ray_x[idx] * dz + dx_ray * neighbor_z
        dy = ray_y[idx] * dz + dy_ray * neighbor_z
        footprint = local_z * np.hypot(dx_ray, dy_ray)
        space_limit = np.minimum(config.max_neighbor_distance_m, footprint + z_limit)
        valid = ((raw > 0) & (np.abs(dz) <= z_limit)
                 & (dx**2 + dy**2 + dz**2 <= space_limit**2))
        return idx[valid]

    geometry_votes = np.zeros(u.size, dtype=np.intp)
    semantic_votes = np.zeros_like(geometry_votes)
    # 高出地面的前景即使被误分为道路，也可由几何邻点独立确认。
    required = np.where(mask[v, u] == 0, config.min_nonpassable_support, 0)
    stride = int(config.neighbor_stride_px)
    radius = int(config.depth_neighbor_size) // 2
    rx, ry = min(radius, width - 1) // stride, min(radius, height - 1) // stride
    for iy in range(-ry, ry + 1):
        for ix in range(-rx, rx + 1):
            if ix == 0 and iy == 0:
                continue
            pending = ((geometry_votes < config.min_depth_neighbor_support)
                       | (semantic_votes < required))
            if not pending.any():
                return ~pending
            du, dv = ix * stride, iy * stride
            matched = consistent_neighbors(du, dv, pending)
            geometry_votes[matched] += 1
            semantic_votes[matched] += mask[v[matched] + dv, u[matched] + du] == 0

    geometric = geometry_votes >= config.min_depth_neighbor_support
    if stride > 1:
        # 稀疏格未包含紧邻的 8 个位置。它们只补充语义支持，不能增加几何票数。
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                if du == 0 and dv == 0:
                    continue
                pending = geometric & (semantic_votes < required)
                if not pending.any():
                    return geometric
                matched = consistent_neighbors(du, dv, pending, semantic_only=True)
                semantic_votes[matched] += 1
    return geometric & (semantic_votes >= required)


@dataclass(frozen=True)
class CorridorConfig:
    """平坦道路的地面拟合、语义边界及立体障碍物阈值。"""

    depth_jump_threshold_m: float = .15
    height_deviation_m: float = .15
    min_vertical_support_m: float = .10
    max_local_grade: float = math.sqrt(3.)  # 相机相对路面的倾角上限 60°，排除近竖直面
    ground_tolerance_m: float = .075
    max_semantic_hole_m: float = .05
    max_normal_gap_fraction: float = .15

    def __post_init__(self):
        for name in ('depth_jump_threshold_m', 'height_deviation_m', 'min_vertical_support_m', 'max_local_grade',
                     'ground_tolerance_m', 'max_semantic_hole_m', 'max_normal_gap_fraction'):
            value = getattr(self, name)
            _finite_scalar(value, name)
            if value < 0:
                raise ValueError(f'{name} 不能为负数')
        if min(self.depth_jump_threshold_m, self.height_deviation_m, self.min_vertical_support_m) <= 0:
            raise ValueError('深度突变、离地高度和竖向支持距离须为正数')
        if self.ground_tolerance_m <= 0:
            raise ValueError('地面拟合容差须为正数')
        if self.max_normal_gap_fraction >= 1:
            raise ValueError('NORMAL 的缺测比例上限须小于 1')


@dataclass(frozen=True)
class LocalSpaceConfig:
    roi: SpatialROI
    depth_range: DepthRange = field(default_factory=DepthRange)
    corridor: CorridorConfig = field(default_factory=CorridorConfig)
    nonpassable: NonpassableConfig = field(default_factory=NonpassableConfig)
    stop_distance_m: float = 3.
    normal_distance_m: float = 5.

    def __post_init__(self):
        _finite_scalar(self.stop_distance_m, 'stop_distance_m')
        _finite_scalar(self.normal_distance_m, 'normal_distance_m')
        if not 0 < self.stop_distance_m < self.normal_distance_m:
            raise ValueError('预警阈值须满足 0 < 停车距离 < 正常距离')


@dataclass(frozen=True)
class GroundEstimate:
    """相机坐标系中的单位向上法线、光心到路面的垂距、内点占比和正交残差。"""
    up_rgb: tuple[float, float, float]
    height_m: float
    inlier_fraction: float
    rmse_m: float

    @property
    def pitch_deg(self):
        return math.degrees(math.atan2(-self.up_rgb[2], math.hypot(*self.up_rgb[:2])))

    @property
    def roll_deg(self):
        return math.degrees(math.atan2(-self.up_rgb[0], -self.up_rgb[1]))


@dataclass(frozen=True)
class RoadSection:
    """通过前向中心线的连续道路横截面。截到视野或 ROI 的一侧只给可见范围。"""
    x_m: float
    left_y_m: float
    right_y_m: float
    left_clipped: bool
    right_clipped: bool

    @property
    def width_m(self):
        return self.left_y_m - self.right_y_m

    @property
    def clipped(self):
        return self.left_clipped or self.right_clipped


@dataclass(frozen=True)
class LocalSpaceResult:
    """坐标均属后轴 FLU，后缀 front_m 只表示沿 Xv 扣除车头偏移后的净距。"""
    end_rear_m: float | None
    warning_state: str
    warning_reason: str = 'NO_MEASUREMENT'
    end_front_m: float | None = None
    dmin_front_m: float | None = None
    obstacle_xyz_m: tuple[float, float, float] | None = None
    nearest_ground_front_m: float | None = None
    first_section_front_m: float | None = None
    # 同一横截面上道路左界、触发终止的横向位置、道路右界的 RGB 像素。
    end_pixels: tuple[tuple[int, int], ...] | None = None
    end_reason: str = 'UNKNOWN'
    ground: GroundEstimate | None = None
    end_xy_m: tuple[float, float] | None = None
    width_section: RoadSection | None = None

    @property
    def dmin_rear_m(self):
        return None if self.obstacle_xyz_m is None else self.obstacle_xyz_m[0]


def _filter_depth(mask, depth, config):
    """先将缺测和超量程深度置零，再去掉四邻域支持同一路面的孤立异深点。"""
    depth = np.where(config.depth_range.valid(depth), depth, np.uint16(0))
    center = depth[1:-1, 1:-1]
    neighbors = (depth[:-2, 1:-1], depth[2:, 1:-1], depth[1:-1, :-2], depth[1:-1, 2:])
    low = np.minimum(np.minimum(neighbors[0], neighbors[1]), np.minimum(neighbors[2], neighbors[3]))
    high = np.maximum(np.maximum(neighbors[0], neighbors[1]), np.maximum(neighbors[2], neighbors[3]))
    nearby_z = low.astype(np.float32) / 1000.
    noise = config.nonpassable.depth_noise_m_per_m2 * nearby_z**2
    # 极值来自两个邻点，各自有一份深度误差预算。
    consistency_mm = 2000. * (config.nonpassable.depth_consistency_threshold_m + noise)
    jump_mm = 1000. * (config.corridor.depth_jump_threshold_m + noise)
    center_mm = center.astype(np.float32)
    road = (mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1]
            & mask[1:-1, :-2] & mask[1:-1, 2:]) == 1
    isolated = (road & (center > 0) & (low > 0) & ((high - low) <= consistency_mm)
                & ((center_mm < low - jump_mm) | (center_mm > high + jump_mm)))
    center[isolated] = 0
    return depth


def _fit_ground(road, corridor):
    """直接在 RGB 相机系拟合 n·p + h = 0，用米制正交距离选内点。"""
    if len(road) < 30:
        return None
    rng = np.random.default_rng(0)
    sample = road[rng.choice(len(road), min(len(road), 2000), replace=False)]
    triples = sample[rng.integers(len(sample), size=(64, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    # RGB 的 Y 轴向下。统一法线朝上，剔除共线样本和近竖直面。
    normals[normals[:, 1] > 0] *= -1
    lengths = np.linalg.norm(normals, axis=1)
    min_up = 1 / math.hypot(1., corridor.max_local_grade)
    keep = (lengths > .01) & (-normals[:, 1] >= min_up * lengths)
    if not keep.any():
        return None
    normals = normals[keep] / lengths[keep, None]
    heights = -np.sum(normals * triples[keep, 0], axis=1)
    fits = (np.abs(sample @ normals.T + heights) <= corridor.ground_tolerance_m) & (heights > 0)
    inliers = fits[:, fits.sum(axis=0).argmax()]
    if inliers.mean() < .5:
        return None
    # 对内点做正交最小二乘，最小特征值对应的方向就是地面法线。
    points = sample[inliers].astype(np.float64)
    center = points.mean(axis=0)
    points -= center
    variance, axes = np.linalg.eigh(points.T @ points / len(points))
    up = axes[:, 0]
    if up[1] > 0:
        up = -up
    height = -float(center @ up)
    if height <= 0 or -up[1] < min_up or variance[1] <= corridor.ground_tolerance_m**2:
        return None
    residual = sample @ up + height
    inliers = np.abs(residual) <= corridor.ground_tolerance_m
    rmse = math.sqrt(np.mean(residual[inliers]**2))
    return GroundEstimate(tuple(up.tolist()), height, float(inliers.mean()), rmse)


@dataclass(frozen=True)
class VehicleGround:
    """后轴系实际路面 n_v·P_v + d_v = 0，保留安装外参不变。"""
    normal: np.ndarray
    d_m: float

    @classmethod
    def from_camera(cls, ground, extrinsics):
        normal = extrinsics.R_vc @ ground.up_rgb
        return cls(normal, float(ground.height_m - normal @ extrinsics.t_vc_m))

    def projection(self, K, extrinsics):
        """先代入 Zv = -(nx Xv + ny Yv + d)/nz，再用固定外参和内参投回 RGB。"""
        nx, ny, nz = self.normal
        ground_xyz = np.array([[1., 0., 0.], [0., 1., 0.], [-nx / nz, -ny / nz, -self.d_m / nz]])
        ground_xyz[:, 2] -= extrinsics.t_vc_m
        return np.asarray(K) @ extrinsics.R_vc.T @ ground_xyz


def _nearest_obstacle(mask, depth, K, plane, camera_height, config, u, v, camera, vehicle):
    """按实测点到拟合地面的有符号距离筛选，返回最小 Xv 对应的同一个三维点。"""
    height = vehicle @ plane.normal + plane.d_m
    # 视线与地面交点的轴向深度差为 Z*height/(camera_height-height)。
    # 水平及向上的视线没有前方地面交点，直接检验离地高度和邻域支持。
    limit = config.corridor.depth_jump_threshold_m + config.nonpassable.depth_noise_m_per_m2 * camera[:, 2]**2
    raised = (height > config.corridor.height_deviation_m) & (
        camera[:, 2] * height > limit * (camera_height - height))
    idx = np.flatnonzero(raised)
    # 近处几像素的错配斑块也能通过邻点检查。沿竖向检查前景的中点和上端。
    z_cam = camera[idx, 2]
    above = v[idx] - np.ceil(config.corridor.min_vertical_support_m * np.asarray(K)[1, 1] / z_cam).astype(int)
    visible = above >= 0
    idx = idx[visible]
    top = above[visible]
    samples = depth[np.stack((top, (top + v[idx]) // 2)), u[idx]]
    delta = np.abs(samples.astype(np.float32) / 1000. - camera[idx, 2])
    idx = idx[np.all((samples > 0) & (delta <= limit[idx]), axis=0)]
    supported = _supported_nonpassable(
        mask, depth, K, u[idx], v[idx], camera[idx], config.nonpassable,
    )
    idx = idx[supported]
    # 相邻列也须形成同深度的竖向表面，排除边缘细条错配。
    surface = np.zeros_like(depth)
    surface[v[idx], u[idx]] = depth[v[idx], u[idx]]
    stride = config.nonpassable.neighbor_stride_px
    cols = np.clip(u[idx] + np.array([[-stride], [stride]]), 0, depth.shape[1] - 1)
    side = surface[v[idx], cols]
    consistent = np.abs(side.astype(np.float32) / 1000. - camera[idx, 2]) <= limit[idx]
    idx = idx[np.any((np.abs(cols - u[idx]) == stride) & (side > 0) & consistent, axis=0)]
    if not idx.size:
        return None
    point = vehicle[idx[np.argmin(vehicle[idx, 0])]]
    # 去除 float32 变换末位误差，避免 3 m 和 5 m 恰好落到阈值的另一侧。
    return tuple(round(float(value), 6) for value in point)


def _ground_visibility(projection, shape, half_width, front):
    """从当前帧四条视野边线求地面可见近界、整条走廊可见近界，均相对车头。"""
    h, w = shape
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]])
    # 齐次逆投影得到 (Xv/Zc, Yv/Zc, 1/Zc)，只保留相机前方的地面交点。
    xyw = np.linalg.solve(projection, corners.T)
    valid = xyw[2] > 0
    nearest = float(np.min(xyw[0, valid] / xyw[2, valid]) - front) if valid.any() else None

    # 图像四边对应四个半平面 aX+bY+c >= 0。两侧同时在画面内需要 aX+c >= |b|W/2。
    u, v, z = projection
    a, b, c = np.stack((u, (w - 1) * z - u, v, (h - 1) * z - v)).T
    rhs = np.abs(b) * half_width - c
    near = np.max(rhs[a > 0] / a[a > 0], initial=-np.inf)
    far = np.min(rhs[a < 0] / a[a < 0], initial=np.inf)
    full = np.isfinite(near) and near <= far and np.all(rhs[a == 0] <= 0)
    return nearest, float(near - front) if full else None


def _ground_pixels(x, y, projection):
    """由后轴系地面坐标直接投影到去畸变 RGB，无需生成俯视图。"""
    pixel = np.stack((x, y, np.ones_like(x)), axis=-1) @ projection.T
    depth = pixel[..., 2]
    uv = pixel[..., :2] / np.maximum(depth[..., None], .001)
    return uv, depth


def _sample_road(mask, projection, x, y):
    uv, z = _ground_pixels(x, y, projection)
    u, v = uv[..., 0], uv[..., 1]
    visible = (z > 0) & (u >= 0) & (u <= mask.shape[1] - 1) & (v >= 0) & (v <= mask.shape[0] - 1)
    pixels = np.rint(v[visible]).astype(int), np.rint(u[visible]).astype(int)
    road = np.zeros_like(visible)
    road[visible] = mask[pixels] == 1
    return road, visible, pixels


def _road_boundary(mask, depth, projection, config, front):
    """走廊搜索使用后轴 Xv，观测支持范围按车头前方的两个预警阈值确定。"""
    roi = config.roi
    offsets = np.arange(0., roi.roi_x_max_m - roi.roi_x_min_m, ROAD_STEP_M)
    xs = np.round(np.append(roi.roi_x_min_m + offsets, roi.roi_x_max_m), 9)
    half = roi.corridor_width_m / 2
    ys = np.linspace(-half, half, 2 * math.ceil(half / ROAD_STEP_M) + 1)
    x, y = np.broadcast_arrays(xs[:, None], ys)
    road, visible, pixels = _sample_road(mask, projection, x, y)
    full_view = np.flatnonzero(visible.all(axis=1))
    if not full_view.size:
        return None, 'UNKNOWN', 'NO_FULL_VIEW'

    # 仅跨过两侧都有完整道路的小缺口。近端已被阻挡时不能跳到后面的绿区。
    first, far = full_view[0], full_view[-1]
    complete = np.flatnonzero(road.all(axis=1))
    if not complete.size or complete[0] != first:
        return None, 'BLOCKED', 'BLOCKED'
    allowed = math.floor(config.corridor.max_semantic_hole_m / ROAD_STEP_M)
    gaps = np.flatnonzero(np.diff(complete) > allowed + 1)
    last = complete[gaps[0]] if gaps.size else complete[-1]
    if last < far:
        # 标记下一条横截面中最靠近车体中心的非道路位置，黄线仍留在完整道路上。
        blocked = ys[~road[last + 1]]
        lateral = float(blocked[np.abs(blocked).argmin()])
        reason = 'ROAD_EDGE'
    else:
        lateral = 0.
        reason = 'LIMIT' if far == len(xs) - 1 else 'FOV'

    # 不让较远处的完整深度掩盖停车区盲区或缺测。只统计实际可见的采样点。
    support = 'SUPPORTED'
    if xs[first] > front + config.stop_distance_m:
        support = 'STOP_ZONE_BLIND'
    else:
        observed = np.zeros_like(visible)
        observed[visible] = (depth[pixels] > 0) & road[visible]
        for threshold in (config.stop_distance_m, config.normal_distance_m):
            near = visible & (x <= front + threshold)
            if observed[near].mean() < 1 - config.corridor.max_normal_gap_fraction:
                support = 'LOW_DEPTH_SUPPORT'
                break
    return (float(xs[last]), lateral), reason, support


def _end_section(mask, projection, roi, end):
    """走廊内部已验证连续，从 End 处的两条走廊边线向外量到首个路缘。"""
    half = roi.corridor_width_m / 2
    limit = roi.roi_width_m / 2
    offsets = np.linspace(half, limit, math.ceil((limit - half) / ROAD_STEP_M) + 1)
    y = np.stack((offsets, -offsets))
    road, visible, _ = _sample_road(mask, projection, np.full_like(y, end), y)
    bounds = []
    clipped = []
    for side in range(2):
        n = int(np.logical_and.accumulate(road[side]).sum())
        cut = n == len(offsets) or not visible[side, n]
        distance = offsets[n - 1] if cut else (offsets[n - 1] + offsets[n]) / 2
        bounds.append(float(distance))
        clipped.append(bool(cut))
    return RoadSection(end, bounds[0], -bounds[1], *clipped)


def _warning(end_front, dmin_front, reason, support, config):
    """只有真实道路边界、可靠几何前景参与风险最小值。两个输入均为车头净距。"""
    risk = dmin_front if dmin_front is not None else math.inf
    source = 'OBSTACLE'
    if reason == 'ROAD_EDGE' and end_front < risk:
        risk, source = end_front, 'ROAD_EDGE'
    if risk < config.stop_distance_m:
        return 'STOP_REQUEST', source
    if risk < config.normal_distance_m:
        return 'WARNING', source
    if support != 'SUPPORTED':
        return 'UNKNOWN', support
    if reason == 'FOV':
        return 'UNKNOWN', 'FOV_LIMIT'
    if end_front < config.normal_distance_m:
        return 'UNKNOWN', 'SHORT_RANGE'
    return 'NORMAL', 'SUPPORTED'


def perceive_local_space(rgb_z_mm, mask, K, config: LocalSpaceConfig, *,
                         extrinsics: CameraExtrinsics) -> LocalSpaceResult:
    """固定后轴外参定位观测点，逐帧地面决定投影和离地高度，车头净距用于预警。"""
    mask, depth = _measurement_grids(mask, rgb_z_mm, extrinsics)
    if mask.max() > 1:
        raise ValueError('分割掩码只能包含类别 0 和 1')
    depth = _filter_depth(mask, depth, config)
    v, u = np.nonzero(depth)
    # 光轴 Zc 仅受有效深度范围约束，不能拿后轴 Xv 的 ROI 代替。
    camera = pixels_to_camera(u, v, depth[v, u], K)
    ground = _fit_ground(camera[mask[v, u] == 1], config.corridor)
    if ground is None:
        return LocalSpaceResult(None, 'UNKNOWN', warning_reason='NO_GROUND')

    front = extrinsics.front_offset_m
    plane = VehicleGround.from_camera(ground, extrinsics)
    projection = plane.projection(K, extrinsics)
    half = config.roi.corridor_width_m / 2
    nearest, first = _ground_visibility(projection, mask.shape, half, front)
    boundary, reason, support = _road_boundary(mask, depth, projection, config, front)

    # 几何预警独立覆盖后轴到车头之间及近处的观测，不被道路 ROI 起点截掉。
    vehicle = camera_to_vehicle(camera, extrinsics.R_vc, extrinsics.t_vc_m)
    far = max(config.roi.roi_x_max_m, front + config.normal_distance_m)
    corridor = (vehicle[:, 0] >= 0) & (vehicle[:, 0] <= far) & (np.abs(vehicle[:, 1]) <= half)
    obstacle = _nearest_obstacle(mask, depth, K, plane, ground.height_m, config,
                                 u[corridor], v[corridor], camera[corridor], vehicle[corridor])

    # Xv 和三维点都保留后轴基准，净距离各减一次前悬基准，保留零和负值。
    dmin_front = round(obstacle[0] - front, 6) if obstacle is not None else None
    end_rear = end_front = section = pixels = None
    if boundary is not None:
        end_rear, lateral = boundary
        end_front = round(end_rear - front, 9)
        section = _end_section(mask, projection, config.roi, end_rear)
        y = np.array([section.left_y_m, lateral, section.right_y_m])
        uv, _ = _ground_pixels(np.full(3, end_rear), y, projection)
        pixels = tuple(map(tuple, np.rint(uv).astype(int).tolist()))

    state, explanation = _warning(end_front, dmin_front, reason, support, config)
    return LocalSpaceResult(end_rear, state, warning_reason=explanation, end_front_m=end_front,
                            dmin_front_m=dmin_front, obstacle_xyz_m=obstacle, ground=ground,
                            nearest_ground_front_m=nearest, first_section_front_m=first,
                            end_reason=reason, end_pixels=pixels, end_xy_m=boundary, width_section=section)
