"""Node-level test that the mask area centroid reaches results[0].pose.pose.position.

`publish_mask_centroid` writes each instance mask's area centroid, in pixels in
the bbox frame, into the hypothesis pose. A detection with no usable mask gets
size_x = size_y = 0 and the centroid left at (0, 0): theta == 0.0 is also a
real axis, so it cannot flag the miss. The fake masks are rotated rectangles,
whose area centroid is their centre; the boxes are offset from those centres
so a test cannot pass on the bbox centre.

Runs through `single_stream_detector`, which uses the base
`create_detections_array` unmodified.
"""
import math

import pytest

import numpy as np

from test_detections_2d import FakeBoxes, FakeResult
from test_oriented_bbox import NAMES, SHAPES, _make, build_result

#: Box centre minus mask centre, in pixels: nonzero so the two cannot be confused.
BOX_OFFSET = (7.0, -5.0)


def offset_result():
    result = build_result()
    result.boxes.xywh[:, 0] += BOX_OFFSET[0]
    result.boxes.xywh[:, 1] += BOX_OFFSET[1]
    return result


def _capture_warnings(node):
    lines = []
    node.get_logger().warning = lambda m, **kw: lines.append(m)
    return lines


def centroid(det):
    p = det.results[0].pose.pose.position
    return p.x, p.y


class TestMaskCentroid:
    def test_off_by_default_leaves_the_pose_at_zero(self, make_node, model_path):
        node, header = _make(make_node, model_path)
        assert node.publish_mask_centroid is False
        msg, _, _ = node.create_detections_array(offset_result(), header)
        for det in msg.detections:
            assert centroid(det) == (0.0, 0.0)
            assert det.bbox.size_x == pytest.approx(50.0)

    def test_centroid_is_the_mask_centre_not_the_box_centre(self, make_node, model_path):
        node, header = _make(make_node, model_path, publish_mask_centroid=True)
        msg, _, _ = node.create_detections_array(offset_result(), header)
        assert len(msg.detections) == len(SHAPES)
        for det, (cx, cy, _, _, _) in zip(msg.detections, SHAPES):
            assert centroid(det) == pytest.approx((cx, cy), abs=1e-4)
            assert det.bbox.center.position.x == pytest.approx(cx + BOX_OFFSET[0], abs=1e-4)
            assert det.bbox.center.position.y == pytest.approx(cy + BOX_OFFSET[1], abs=1e-4)

    def test_alone_it_leaves_theta_and_sizes_axis_aligned(self, make_node, model_path):
        node, header = _make(make_node, model_path, publish_mask_centroid=True)
        msg, _, _ = node.create_detections_array(offset_result(), header)
        for det in msg.detections:
            assert det.bbox.center.theta == 0.0
            assert det.bbox.size_x == pytest.approx(50.0)
            assert det.bbox.size_y == pytest.approx(50.0)

    def test_with_the_moments_axis_as_deployed(self, make_node, model_path):
        node, header = _make(make_node, model_path, publish_mask_centroid=True,
                             publish_oriented_bbox=True, oriented_bbox_size_mode='moments')
        msg, _, _ = node.create_detections_array(offset_result(), header)
        for det, (cx, cy, length, width, deg) in zip(msg.detections, SHAPES):
            assert centroid(det) == pytest.approx((cx, cy), abs=1e-4)
            assert math.degrees(det.bbox.center.theta) == pytest.approx(deg, abs=1e-4)
            assert det.bbox.size_x / det.bbox.size_y == pytest.approx(length / width, abs=1e-6)

    def test_unusable_mask_is_flagged_by_zero_sizes(self, make_node, model_path):
        import numpy as np

        node, header = _make(make_node, model_path, publish_mask_centroid=True,
                             publish_oriented_bbox=True, oriented_bbox_size_mode='moments')
        result = offset_result()
        result.masks.xy[1] = np.array([[10.0, 10.0], [20.0, 20.0]])   # no area
        msg, _, _ = node.create_detections_array(result, header)
        good, bad = msg.detections
        assert centroid(good) == pytest.approx(SHAPES[0][:2], abs=1e-4)
        assert good.bbox.size_x > 0 and good.bbox.size_y > 0
        assert (bad.bbox.size_x, bad.bbox.size_y) == (0.0, 0.0)
        assert centroid(bad) == (0.0, 0.0)
        assert bad.bbox.center.theta == 0.0

    def test_no_masks_at_all_flags_every_detection(self, make_node, model_path):
        node, header = _make(make_node, model_path, publish_mask_centroid=True)
        result = offset_result()
        result.masks = None
        msg, _, _ = node.create_detections_array(result, header)
        for det in msg.detections:
            assert (det.bbox.size_x, det.bbox.size_y) == (0.0, 0.0)
            assert centroid(det) == (0.0, 0.0)

    def test_no_masks_warns_once_across_frames(self, make_node, model_path):
        node, header = _make(make_node, model_path, publish_mask_centroid=True)
        warnings = _capture_warnings(node)
        for _ in range(2):
            result = offset_result()
            result.masks = None
            node.create_detections_array(result, header)
        assert len(warnings) == 1
        assert 'no instance masks' in warnings[0]

    def test_masks_present_do_not_warn(self, make_node, model_path):
        node, header = _make(make_node, model_path, publish_mask_centroid=True)
        warnings = _capture_warnings(node)
        node.create_detections_array(offset_result(), header)
        assert warnings == []

    def test_no_masks_with_the_flag_off_does_not_warn(self, make_node, model_path):
        node, header = _make(make_node, model_path)
        warnings = _capture_warnings(node)
        result = offset_result()
        result.masks = None
        node.create_detections_array(result, header)
        assert warnings == []

    def test_empty_frame_from_a_segmentation_model_does_not_warn(self, make_node, model_path):
        # A segmentation model also returns masks=None, but only when there are
        # no boxes. That is a normal frame, not a detect-only model.
        node, header = _make(make_node, model_path, publish_mask_centroid=True)
        warnings = _capture_warnings(node)
        empty = FakeResult(FakeBoxes([], [], [], None), None, NAMES, (96, 160),
                           np.zeros((96, 160, 3), dtype=np.uint8))
        msg, _, _ = node.create_detections_array(empty, header)
        assert msg.detections == []
        assert warnings == []

    def test_is_live_reconfigurable(self, make_node, model_path):
        from rclpy.parameter import Parameter

        node, header = _make(make_node, model_path)
        ok = node.parameter_change_callback(
            [Parameter('publish_mask_centroid', Parameter.Type.BOOL, True)])
        assert ok.successful and node.publish_mask_centroid is True
        msg, _, _ = node.create_detections_array(offset_result(), header)
        assert centroid(msg.detections[0]) == pytest.approx(SHAPES[0][:2], abs=1e-4)
