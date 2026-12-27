"""使用针孔模型生成平路和竖直前景，无需连接相机。"""

import csv
import io
import unittest
from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock

import numpy as np

from geometry import camera_to_vehicle, installation_rotation
import local_space_perception as perception
import rgb_depth_align as app


class CorridorEndTest(unittest.TestCase):
    def setUp(self):
        # 原回归数据以光心地面投影为起点。把模拟相机放在车头上方，原期望值即车头净距。
        _, _, self.config, installation = app._parse_args([])
        self.nominal = installation.for_rectified_rgb(np.eye(4))
        self.front = self.nominal.front_offset_m
        self.extrinsics = replace(self.nominal, t_vc_m=np.array([self.front, 0., .8]))
        self.K = np.array([[677.138, 0., 445.923], [0., 677.138, 251.228], [0., 0., 1.]])
        v, u = np.indices((512, 896))
        self.ray_y = (self.K[0, 2] - u) / self.K[0, 0]
        self.ray_z = (self.K[1, 2] - v) / self.K[1, 1]
        self.ground()

    def ground(self, slope=0.):
        self.x = .8 / np.maximum(slope - self.ray_z, .001)
        self.mask = (self.x <= 12).astype(np.uint8)
        self.depth = np.rint(self.x * self.mask * 1000).astype(np.uint16)

    def nominal_scene(self):
        """导航预设的水平相机，平坦地面可见部分延伸到光轴前方 16 m。"""
        self.extrinsics = self.nominal
        self.x = 2.4 / np.maximum(-self.ray_z, .001)
        self.mask = (self.x <= 16).astype(np.uint8)
        self.depth = np.rint(self.x * self.mask * 1000).astype(np.uint16)

    def tilted_camera(self, pitch, roll, height, road_end=14.):
        """已知姿态下用像素射线与平路求交，并模拟视差量化。"""
        self.extrinsics = replace(self.extrinsics, R_vc=installation_rotation(roll, pitch, 0.),
                                  t_vc_m=np.array([self.front, 0., height]))
        a, b = np.deg2rad([pitch, roll])
        down = np.cos(b) * self.ray_z + np.sin(b) * self.ray_y
        depth = height / np.maximum(np.sin(a) - np.cos(a) * down, .001)
        forward = depth * (np.cos(a) + np.sin(a) * down)
        self.mask = ((forward < road_end) & (depth < 20)).astype(np.uint8)
        self.depth = np.rint(200000 / np.maximum(np.rint(200 / depth), 1) * self.mask).astype(np.uint16)

    def obstacle(self, distance, side=0., width=.44, green=False):
        foreground = ((self.x >= distance) & (np.abs(self.ray_y * distance - side) < width / 2)
                      & (self.ray_z * distance < .9))
        self.depth[foreground] = int(distance * 1000)
        self.mask[foreground] = int(green)

    def measure(self):
        result = perception.perceive_local_space(self.depth, self.mask, self.K, self.config,
                                                 extrinsics=self.extrinsics)
        if result.end_front_m is None:
            self.assertIsNone(result.width_section)
            self.assertIsNone(result.end_pixels)
        else:
            self.assertEqual(result.width_section.x_m, result.end_rear_m)
            self.assertAlmostEqual(result.end_rear_m - self.front, result.end_front_m)
            self.assertEqual(result.end_xy_m[0], result.end_rear_m)
            self.assertGreaterEqual(result.width_section.width_m, self.config.roi.corridor_width_m)
            u, v = result.end_pixels[1]
            self.assertEqual(self.mask[v, u], 1)
        return result

    def test_depth_filter_keeps_twenty_metres_inclusive(self):
        depth = np.array([[0, 1, 19999, 20000, 20001, 65534, 65535]], np.uint16)
        mask = np.ones_like(depth, dtype=np.uint8)
        filtered = perception._filter_depth(mask, depth, self.config)
        np.testing.assert_array_equal(filtered, [[0, 1, 19999, 20000, 0, 0, 0]])
        self.assertEqual(depth[0, 4], 20001)
        with self.assertRaises(ValueError):
            perception.DepthRange(max_depth_m=20.001)

    def test_invalid_and_far_depth_behave_as_missing(self):
        self.mask[self.x >= 6.1] = 0
        self.depth[self.x >= 4.] = 0
        reference = self.measure()
        self.assertAlmostEqual(reference.end_front_m, 6.1, delta=.1)
        self.assertEqual(reference.warning_state, 'UNKNOWN')
        for value in (20001, 65535):
            self.depth[self.x >= 4.] = value
            self.assertEqual(self.measure(), reference)

    def test_downward_camera_does_not_shorten_flat_road(self):
        self.tilted_camera(18, 0, 1.35)
        result = self.measure()
        self.assertEqual((result.end_front_m, result.end_reason, result.warning_state), (10., 'LIMIT', 'NORMAL'))
        self.assertGreater(result.ground.inlier_fraction, .95)
        self.assertLess(result.ground.rmse_m, .02)

    def test_boundary_under_changing_camera_pose(self):
        for pitch, roll, height in [(4, 3, .8), (14, -9, 1.25), (20, 8, 1.5), (25, 0, 1.25)]:
            with self.subTest(pitch=pitch, roll=roll):
                self.tilted_camera(pitch, roll, height, road_end=7.)
                b = np.deg2rad(roll)
                y = (np.cos(b) * self.ray_y - np.sin(b) * self.ray_z) * self.depth / 1000.
                self.mask[(y > 1.6) | (y < -1.1)] = 0
                result = self.measure()
                self.assertEqual(result.end_reason, 'ROAD_EDGE')
                self.assertAlmostEqual(result.end_front_m, 7., delta=.1)
                self.assertAlmostEqual(result.width_section.left_y_m, 1.6, delta=.05)
                self.assertAlmostEqual(result.width_section.right_y_m, -1.1, delta=.05)
                self.assertAlmostEqual(result.ground.pitch_deg, pitch, delta=.15)
                self.assertAlmostEqual(result.ground.roll_deg, roll, delta=.15)
                self.assertAlmostEqual(result.ground.height_m, height, delta=.01)
                left, marker, right = result.end_pixels
                self.assertLess(left[0], marker[0])
                self.assertLess(marker[0], right[0])
                self.assertAlmostEqual((left[1] - right[1]) / (right[0] - left[0]),
                                       np.tan(np.deg2rad(roll)), delta=.015)

    def test_steep_view_limits_visible_length(self):
        self.tilted_camera(30, 8, 1.4)
        result = self.measure()
        self.assertEqual((result.end_reason, result.warning_state), ('FOV', 'UNKNOWN'))
        self.assertTrue(7 < result.end_front_m < 10)
        self.assertTrue(all(0 <= y < 512 for x, y in result.end_pixels))

    def test_failed_fit_does_not_use_nominal_ground(self):
        self.mask[:] = 1
        self.depth[:] = 2500  # 只有正对镜头的竖直面
        self.assertEqual(self.measure(), perception.LocalSpaceResult(None, 'UNKNOWN', warning_reason='NO_GROUND'))

    def test_pose_keeps_installation_yaw_and_offsets(self):
        self.tilted_camera(20, 8, 1.5)
        ground = self.measure().ground
        c, s = np.cos(.2), np.sin(.2)
        yaw = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        ext = replace(self.extrinsics, R_vc=yaw @ self.extrinsics.R_vc, t_vc_m=np.array([.3, .1, .8]))
        plane = perception.VehicleGround.from_camera(ground, ext)
        np.testing.assert_allclose(ext.t_vc_m, [.3, .1, .8])
        self.assertAlmostEqual(np.arctan2(ext.R_vc[1, 2], ext.R_vc[0, 2]), .2, places=5)
        np.testing.assert_allclose(plane.normal, [0., 0., 1.], atol=.003)
        # 真实相机到地面 1.5 m，安装高度 .8 m，故地面在 Zv = -.7 m。
        self.assertAlmostEqual(plane.d_m, .7, delta=.01)
        self.assertAlmostEqual(plane.normal @ ext.t_vc_m + plane.d_m, ground.height_m, places=6)

    def test_local_depth_hole(self):
        y = self.ray_y * self.x
        self.depth[(y > .34) & (y < .60) & (self.x > 4) & (self.x < 4.7)] = 0
        result = self.measure()
        self.assertEqual((result.end_front_m, result.end_reason, result.warning_state), (10., 'LIMIT', 'NORMAL'))

    def test_missing_far_depth_changes_quality_only(self):
        self.depth[self.x >= 4] = 0
        result = self.measure()
        self.assertEqual((result.end_front_m, result.warning_state), (10., 'UNKNOWN'))
        self.mask[self.x >= 7] = 0
        result = self.measure()
        self.assertEqual(result.end_reason, 'ROAD_EDGE')
        self.assertAlmostEqual(result.end_front_m, 7., delta=.1)

    def test_side_boundary_on_tilted_ground(self):
        self.ground(.06)
        self.mask[(self.x >= 6) & (self.ray_y * self.x > .42)] = 0
        result = self.measure()
        self.assertEqual(result.end_reason, 'ROAD_EDGE')
        self.assertAlmostEqual(result.end_front_m, 6., delta=.1)
        self.assertLess(result.end_pixels[1][0], self.K[0, 2])

    def test_machine_mask_interrupts_road(self):
        self.mask[self.x >= 7] = 0
        self.obstacle(4., side=.35)
        result = self.measure()
        self.assertEqual((result.end_reason, result.warning_state), ('ROAD_EDGE', 'WARNING'))
        self.assertAlmostEqual(result.end_front_m, 4., delta=.10)
        self.assertAlmostEqual(result.dmin_front_m, 4., delta=.01)
        self.assertTrue(result.width_section.clipped)

    def test_road_edge_before_obstacle(self):
        self.mask[self.x >= 5] = 0
        self.obstacle(8.)
        result = self.measure()
        self.assertEqual(result.end_reason, 'ROAD_EDGE')
        self.assertAlmostEqual(result.end_front_m, 5., delta=.1)
        self.assertAlmostEqual(result.dmin_front_m, 8., delta=.01)

    def test_nearer_geometry_changes_warning_only(self):
        self.obstacle(7., side=-.4)
        self.obstacle(2.5, side=.4, green=True)
        result = self.measure()
        self.assertEqual((result.end_reason, result.warning_state), ('ROAD_EDGE', 'STOP_REQUEST'))
        self.assertAlmostEqual(result.end_front_m, 7., delta=.10)
        self.assertAlmostEqual(result.dmin_front_m, 2.5, delta=.01)
        self.assertLess(result.end_xy_m[1], 0.)  # 右侧道路边缘，左侧前景仅触发预警

    def test_1226_green_road_with_foreground_depth(self):
        # 合成录屏典型读数，固定绿色道路和横向边界，仅修改前景深度。
        y = self.ray_y * self.x
        self.mask[(y > 1.4) | (y < -1.15)] = 0
        road = self.mask.copy()
        for distance, state in [(2.58, 'STOP_REQUEST'), (3.24, 'WARNING'), (5.45, 'NORMAL')]:
            with self.subTest(distance=distance):
                self.ground()
                self.obstacle(distance, green=True)
                self.mask = road
                result = self.measure()
                self.assertEqual((result.end_front_m, result.end_reason), (10., 'LIMIT'))
                self.assertEqual(result.warning_state, state)
                self.assertAlmostEqual(result.dmin_front_m, distance, delta=.01)
                self.assertAlmostEqual(result.width_section.width_m, 2.55, delta=.06)

    def test_no_full_section_before_close_foreground(self):
        self.obstacle(1.5)
        result = self.measure()
        self.assertIsNone(result.end_front_m)
        self.assertEqual((result.end_reason, result.warning_state), ('BLOCKED', 'STOP_REQUEST'))
        self.assertAlmostEqual(result.dmin_front_m, 1.5, delta=.01)

    def test_outside_corridor_and_isolated_noise(self):
        self.obstacle(4., side=1.4, width=1.)
        self.depth[330, 440] = 2200
        self.mask[390, 450] = 0
        self.config = replace(self.config, roi=replace(self.config.roi, roi_x_max_m=self.front + 8.))
        result = self.measure()
        self.assertEqual((result.end_front_m, result.end_reason), (8., 'LIMIT'))
        self.assertIsNone(result.dmin_front_m)

    def test_near_stereo_mismatch_at_image_edge(self):
        self.depth[420:425, :16] = 639
        self.depth[100:180, 50:52] = 5000
        self.assertEqual(self.measure().end_reason, 'LIMIT')

    def test_narrow_stereo_streak(self):
        self.depth[180:260, 410:412] = 5000
        self.assertEqual(self.measure().end_reason, 'LIMIT')

    def test_wide_machine_with_missing_background(self):
        self.depth[self.x > 6] = 0
        self.obstacle(6., width=2.)
        result = self.measure()
        self.assertEqual(result.end_reason, 'ROAD_EDGE')
        self.assertAlmostEqual(result.end_front_m, 6., delta=.10)
        self.assertAlmostEqual(result.dmin_front_m, 6., delta=.01)

    def test_width_is_at_end_even_when_nearer_section_is_narrower(self):
        y = self.ray_y * self.x
        self.mask[(y > 1.45) | (y < -1.05)] = 0
        self.mask[(self.x >= 6.) & (self.x < 7.) & ((y > 1.) | (y < -.9))] = 0
        result = self.measure()
        target = result.width_section
        self.assertEqual(target.x_m, self.front + 10.)
        self.assertFalse(target.clipped)
        self.assertAlmostEqual(target.left_y_m, 1.45, delta=.05)
        self.assertAlmostEqual(target.right_y_m, -1.05, delta=.05)
        self.assertAlmostEqual(target.width_m, 2.5, delta=.06)
        self.assertEqual(result.end_reason, 'LIMIT')

    def test_width_at_last_complete_section_before_machine(self):
        # 5 m、6 m 和远端道路宽度各异，6 m 处仅有一侧被占，远处仍有绿区。
        y = self.ray_y * self.x
        self.mask[np.abs(y) > 2.0] = 0
        self.mask[(self.x > 5.5) & (self.x < 6.5) & ((y > 1.25) | (y < -1.05))] = 0
        self.obstacle(6., side=.65, width=.4)
        result = self.measure()
        self.assertEqual(result.end_reason, 'ROAD_EDGE')
        self.assertAlmostEqual(result.end_front_m, 6., delta=.1)
        self.assertAlmostEqual(result.width_section.width_m, 2.30, delta=.06)
        self.assertGreater(result.end_xy_m[1], 0.)
        left, _, right = result.end_pixels
        self.assertAlmostEqual((right[0] - left[0]) * result.end_front_m / self.K[0, 0],
                               result.width_section.width_m, delta=.02)

    def test_does_not_skip_blocked_near_road_to_distant_green(self):
        self.mask[(self.x < 3.) & (np.abs(self.ray_y * self.x) < .3)] = 0
        result = self.measure()
        self.assertEqual(result.end_reason, 'BLOCKED')
        self.assertIsNone(result.end_front_m)

    def test_only_bridge_a_small_hole_between_complete_sections(self):
        # 在 3 m 附近一行像素只覆盖一条采样线，中间的小洞可跨，末端不能外推。
        v = round(self.K[1, 2] + .8 * self.K[1, 1] / 3.)
        self.mask[v, 430:460] = 0
        self.assertEqual(self.measure().end_front_m, 10.)
        self.config = replace(self.config, roi=replace(self.config.roi, roi_x_max_m=self.front + 3.))
        result = self.measure()
        self.assertAlmostEqual(result.end_front_m, 2.95)
        self.assertEqual(result.end_reason, 'ROAD_EDGE')

    def test_widening_roi_only_changes_width_coverage(self):
        y = self.ray_y * self.x
        self.mask[(y > 1.7) | (y < -5.1)] = 0
        wide = self.measure()
        self.config = replace(self.config, roi=replace(self.config.roi, roi_width_m=6.))
        narrow = self.measure()
        self.assertEqual(wide.end_xy_m, narrow.end_xy_m)
        self.assertFalse(wide.width_section.clipped)
        self.assertAlmostEqual(wide.width_section.width_m, 6.8, delta=.10)
        self.assertTrue(narrow.width_section.right_clipped)
        self.assertAlmostEqual(narrow.width_section.width_m, 4.7, delta=.06)

    def test_width_stops_at_first_gap_on_each_side(self):
        y = self.ray_y * self.x
        self.mask[((1.2 < y) & (y < 1.6)) | ((-1.8 < y) & (y < -1.4))] = 0
        section = self.measure().width_section
        self.assertAlmostEqual(section.left_y_m, 1.2, delta=.05)
        self.assertAlmostEqual(section.right_y_m, -1.4, delta=.05)
        self.assertFalse(section.clipped)

    def test_roi_clipping_reports_lower_bound_only(self):
        self.config = replace(self.config, roi=replace(self.config.roi, roi_width_m=4.))
        result = self.measure()
        self.assertTrue(result.width_section.left_clipped and result.width_section.right_clipped)
        self.assertEqual(result.width_section.width_m, 4.)
        self.mask[self.ray_y * self.x < -1.2] = 0
        result = self.measure()
        self.assertTrue(result.width_section.left_clipped)
        self.assertFalse(result.width_section.right_clipped)
        self.assertTrue(result.width_section.clipped)
        self.assertAlmostEqual(result.width_section.width_m, 3.2, delta=.05)

    def test_view_clipping_does_not_count_as_narrowing(self):
        self.config = replace(self.config, roi=replace(self.config.roi, roi_x_max_m=self.front + 3.))
        result = self.measure()
        self.assertTrue(result.width_section.clipped)
        self.assertLess(result.width_section.width_m, self.config.roi.roi_width_m)
        self.assertEqual(result.end_front_m, 3.)

    def test_road_ends_before_five_metres(self):
        self.mask[self.x > 4.] = 0
        result = self.measure()
        self.assertAlmostEqual(result.end_front_m, 4., delta=.1)
        self.assertEqual((result.end_reason, result.warning_state), ('ROAD_EDGE', 'WARNING'))
        self.assertIsNone(result.dmin_front_m)
        self.assertTrue(result.width_section.clipped)

    def test_vehicle_and_margin_change_which_section_is_measured(self):
        y = self.ray_y * self.x
        self.mask[(y > 1.45) | (y < -1.3) | ((self.x >= 6.) & (y > .85))] = 0
        for width, margin, end in [(1., .25, 10.), (1.5, .25, 6.), (1., .5, 6.)]:
            with self.subTest(width=width, margin=margin):
                self.config = replace(self.config, roi=replace(self.config.roi, vehicle_width_m=width, safety_margin_m=margin))
                result = self.measure()
                self.assertAlmostEqual(result.end_front_m, end, delta=.10)
                self.assertAlmostEqual(result.width_section.width_m, 2.15 if end == 10. else 2.75, delta=.06)

    def test_unknown_when_no_road_or_obstacle(self):
        self.mask[:] = 0
        self.assertEqual(self.measure(), perception.LocalSpaceResult(None, 'UNKNOWN', warning_reason='NO_GROUND'))

    def test_depth_loss(self):
        self.depth[:] = 0
        self.assertEqual(self.measure(), perception.LocalSpaceResult(None, 'UNKNOWN', warning_reason='NO_GROUND'))

    def test_navigation_origin_and_cli_front_roi(self):
        ext = self.nominal
        self.assertFalse(ext.calibrated)
        np.testing.assert_array_equal(ext.R_vc, [[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        point = camera_to_vehicle([[0., 0., 5.]], ext.R_vc, ext.t_vc_m)[0]
        np.testing.assert_allclose(point, [6.8, 0., 2.4], atol=1e-6)
        self.assertAlmostEqual(float(point[0]) - self.front, 4.6, places=6)
        self.assertEqual(self.config.roi, perception.SpatialROI(1., .25, 2.2, 12.2, 12.))
        _, _, config, ext = app._parse_args(['--roi-x-min-m', '1', '--roi-x-max-m', '6',
                                             '--camera-height-m', '2.1'])
        np.testing.assert_allclose([config.roi.roi_x_min_m, config.roi.roi_x_max_m], [3.2, 8.2])
        self.assertEqual(config.depth_range.max_depth_m, 20.)
        self.assertEqual(ext.t_vc_m[2], 2.1)
        self.nominal_scene()
        self.extrinsics = ext.for_rectified_rgb(np.eye(4))
        result = self.measure()
        self.assertAlmostEqual(result.ground.height_m, 2.4, delta=.002)
        self.assertAlmostEqual(result.first_section_front_m, 5.856, delta=.002)

    def test_rotation_order_and_rectified_composition(self):
        # 用独立的逐轴标量旋转验证非零欧拉角及实际点的平移。
        roll, pitch, yaw = 13., 18., -23.
        r, p, a = np.deg2rad([roll, pitch, yaw])
        translation = np.array([1.6, -.2, 2.35])
        ext = replace(perception.load_extrinsics(), R_vc=installation_rotation(roll, pitch, yaw),
                      t_vc_m=translation)
        frame = np.eye(4)
        frame[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        frame[:3, 3] = [.02, -.03, .01]
        rect = ext.for_rectified_rgb(frame)
        point = np.array([.3, .4, 5.])
        xc, yc, zc = frame[:3, :3] @ point + frame[:3, 3]
        x, y, z = zc, -xc, -yc
        y, z = np.cos(r)*y - np.sin(r)*z, np.sin(r)*y + np.cos(r)*z
        x, z = np.cos(p)*x + np.sin(p)*z, -np.sin(p)*x + np.cos(p)*z
        x, y = np.cos(a)*x - np.sin(a)*y, np.sin(a)*x + np.cos(a)*y
        actual = camera_to_vehicle([point], rect.R_vc, rect.t_vc_m)[0]
        np.testing.assert_allclose(actual, [x, y, z] + translation, atol=1e-6)
        with self.assertRaises(ValueError):
            rect.for_rectified_rgb(frame)

    def test_nominal_blind_zone_and_rear_end(self):
        self.nominal_scene()
        result = self.measure()
        near = 2.4 * self.K[1, 1] / (511 - self.K[1, 2]) + 1.8 - 2.2
        self.assertAlmostEqual(result.nearest_ground_front_m, near, delta=.002)
        self.assertAlmostEqual(result.first_section_front_m, near, delta=.002)
        self.assertEqual((result.end_rear_m, result.end_front_m, result.end_reason), (12.2, 10., 'LIMIT'))
        self.assertEqual((result.warning_state, result.warning_reason), ('UNKNOWN', 'STOP_ZONE_BLIND'))
        self.assertIsNone(result.obstacle_xyz_m)
        # 仅中心受阻，路边仍有足够路面用于拟合。最后完整采样点在后轴前方 8.2 m。
        self.mask[(self.x + 1.8 >= 8.225) & (np.abs(self.x * self.ray_y) < .3)] = 0
        result = self.measure()
        self.assertEqual((result.end_rear_m, result.end_front_m, result.end_reason), (8.2, 6., 'ROAD_EDGE'))
        self.assertEqual(result.warning_state, 'UNKNOWN')

    def test_geometry_uses_real_rear_point_and_front_clearance(self):
        for rear, clearance, expected in [(5., 2.8, 'STOP_REQUEST'), (6., 3.8, 'WARNING'),
                                          (5.2, 3., 'WARNING'), (2.2, 0., 'STOP_REQUEST'),
                                          (2., -.2, 'STOP_REQUEST')]:
            with self.subTest(rear=rear):
                self.nominal_scene()
                z = round(rear - 1.8, 3)
                self.obstacle(z, side=.04, width=min(.4, z*.4))
                result = self.measure()
                self.assertEqual((result.dmin_rear_m, result.dmin_front_m), (rear, clearance))
                self.assertEqual((result.warning_state, result.warning_reason), (expected, 'OBSTACLE'))
                x, y, height = result.obstacle_xyz_m
                self.assertEqual(x, rear)
                u = round(self.K[0, 2] - y * self.K[0, 0] / z)
                v = round(self.K[1, 2] - (height - 2.4) * self.K[1, 1] / z)
                self.assertEqual(self.depth[v, u], round(z * 1000))
                self.assertAlmostEqual(y, self.ray_y[v, u] * z, places=5)
                self.assertAlmostEqual(height, 2.4 + self.ray_z[v, u] * z, places=5)

    def test_geometry_inside_excluded_near_roi(self):
        self.nominal_scene()
        self.config = replace(self.config, roi=replace(self.config.roi, roi_x_min_m=self.front + 6.))
        self.obstacle(3.2, side=.2)
        result = self.measure()
        self.assertEqual((result.dmin_front_m, result.warning_state), (2.8, 'STOP_REQUEST'))

    def test_front_thresholds_and_competing_risks(self):
        for distance, expected in [(2.999, 'STOP_REQUEST'), (3., 'WARNING'),
                                   (4.999, 'WARNING'), (5., 'NORMAL')]:
            with self.subTest(distance=distance):
                self.ground()
                self.obstacle(distance, green=True)
                result = self.measure()
                self.assertEqual(result.dmin_front_m, distance)
                self.assertEqual(result.warning_state, expected)
                self.assertEqual(perception._warning(distance, 6., 'ROAD_EDGE', 'SUPPORTED',
                                                     self.config)[0], expected)
        self.assertEqual(perception._warning(2.9, 4., 'ROAD_EDGE', 'SUPPORTED', self.config),
                         ('STOP_REQUEST', 'ROAD_EDGE'))
        self.assertEqual(perception._warning(4., 2.9, 'ROAD_EDGE', 'SUPPORTED', self.config),
                         ('STOP_REQUEST', 'OBSTACLE'))
        for cause in ('FOV', 'LIMIT'):
            self.assertEqual(perception._warning(2., None, cause, 'SUPPORTED', self.config)[0], 'UNKNOWN')

    def test_missing_stop_zone_cannot_be_hidden_by_far_depth(self):
        self.depth[self.x < 3.05] = 0
        result = self.measure()
        self.assertEqual((result.end_front_m, result.warning_state, result.warning_reason),
                         (10., 'UNKNOWN', 'LOW_DEPTH_SUPPORT'))

    def test_same_physical_width_after_rear_origin_shift(self):
        self.mask[(self.x >= 6.) | (np.abs(self.x * self.ray_y) >= 1.35)] = 0
        original = self.measure()
        shift = 1.25
        self.front += shift
        self.extrinsics = replace(self.extrinsics, t_vc_m=self.extrinsics.t_vc_m + [shift, 0., 0.],
                                  front_offset_m=self.front)
        self.config = replace(self.config, roi=perception.SpatialROI.from_front(1., .25, self.front, 0., 10., 12.))
        shifted = self.measure()
        self.assertEqual(shifted.end_front_m, original.end_front_m)
        self.assertAlmostEqual(shifted.end_rear_m - original.end_rear_m, shift)
        self.assertEqual(shifted.width_section.width_m, original.width_section.width_m)
        self.assertEqual(shifted.end_pixels, original.end_pixels)

    def test_grade_uses_signed_height_and_ground_projection(self):
        self.ground(.10)
        self.mask[self.x > 7.] = 0
        result = self.measure()
        self.assertIsNone(result.dmin_rear_m)
        self.assertAlmostEqual(result.end_front_m, 7., delta=.10)
        plane = perception.VehicleGround.from_camera(result.ground, self.extrinsics)
        expected = np.array([-.1, 0., 1.]) / np.hypot(.1, 1.)
        np.testing.assert_allclose(plane.normal, expected, atol=.001)
        u, v = result.end_pixels[1]
        expected_v = self.K[1, 2] + self.K[1, 1] * (.8 / result.end_front_m - .10)
        self.assertAlmostEqual(v, expected_v, delta=.55)

    def test_sloped_road_with_three_mount_angles_and_offset(self):
        # 射线与已知地面独立求交，作为含三轴安装角、横向偏置、纵坡和横坡的真值。
        rotation = installation_rotation(5., 18., -6.)
        position = np.array([1.8, .33, 2.4])
        self.extrinsics = replace(self.nominal, R_vc=rotation, t_vc_m=position)
        rays = np.stack((-self.ray_y, -self.ray_z, np.ones_like(self.ray_y)), axis=-1) @ rotation.T
        normal = np.array([-.04, .03, 1.])
        depth = (position @ normal) / np.maximum(-rays @ normal, .001)
        x, y, _ = (rays * depth[..., None] + position).transpose(2, 0, 1)
        self.mask = ((x < 9.35) & (y < 1.55) & (y > -1.2)).astype(np.uint8)
        self.depth = np.rint(np.where(depth <= 20., depth, 0.) * 1000.).astype(np.uint16)
        result = self.measure()
        plane = perception.VehicleGround.from_camera(result.ground, self.extrinsics)
        np.testing.assert_allclose(plane.normal, normal / np.linalg.norm(normal), atol=.001)
        self.assertAlmostEqual(plane.d_m, 0., delta=.002)
        self.assertAlmostEqual(result.end_rear_m, 9.35, delta=.06)
        self.assertAlmostEqual(result.width_section.left_y_m, 1.55, delta=.04)
        self.assertAlmostEqual(result.width_section.right_y_m, -1.2, delta=.04)
        self.assertLess(result.nearest_ground_front_m, result.first_section_front_m)
        self.assertIsNone(result.dmin_front_m)
        self.assertEqual(result.warning_state, 'NORMAL')

    def test_ground_visible_beyond_road_roi_is_still_usable_for_fit(self):
        self.nominal_scene()
        self.config = replace(self.config, roi=replace(self.config.roi, roi_x_max_m=self.front + 3.))
        result = self.measure()
        self.assertAlmostEqual(result.ground.height_m, 2.4, delta=.002)
        self.assertIsNone(result.end_rear_m)
        self.assertEqual((result.warning_state, result.warning_reason), ('UNKNOWN', 'NO_FULL_VIEW'))
        self.obstacle(4.2)
        result = self.measure()
        self.assertEqual((result.dmin_front_m, result.warning_state), (3.8, 'WARNING'))

    def test_stale_measurement_clears_risk_and_csv_preserves_negative_distance(self):
        self.nominal_scene()
        self.obstacle(.2, width=.08)
        result = self.measure()
        self.assertIs(app._result_for_age(result, 500., 500.), result)
        for age in (-.1, 500.1):
            stale = app._result_for_age(result, age, 500.)
            self.assertEqual((stale.warning_state, stale.warning_reason), ('UNKNOWN', 'STALE'))
            self.assertIsNone(stale.dmin_front_m)
            self.assertIsNone(stale.obstacle_xyz_m)
            self.assertIsNone(stale.end_rear_m)
        blank = np.zeros((*self.mask.shape, 3), dtype=np.uint8)
        for r in (stale, result):
            self.assertEqual(app._render_preview(blank, self.mask, r).shape, blank.shape)
        self.assertIn('Dmin Front: -0.20 m', app._measurement_lines(result, 15.))
        self.assertIn('Dmin Front: N/A', app._measurement_lines(stale, 15.))
        frame = Mock()
        frame.getSequenceNum.return_value = 123
        frame.getTimestamp.return_value = frame.getTimestampDevice.return_value = timedelta(seconds=1)
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(app.MEASUREMENT_COLUMNS)
        app._write_measurement(writer, frame, result)
        row = next(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual((row['dmin_front_m'], row['dmin_rear_m'], row['obstacle_x_m']), ('-0.2', '2.0', '2.0'))
        self.assertEqual(row['end_rear_m'], '')
        self.assertEqual(row['warning_state'], 'STOP_REQUEST')


if __name__ == '__main__':
    unittest.main()
