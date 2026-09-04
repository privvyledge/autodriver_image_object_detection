"""The detector's per-frame stage decomposition, driven through the REAL node.

Why an integration test and not a unit test with fakes. The stages live inside
`_inference_worker` and `create_detections_array` as `with self.profiler.measure(...)`
blocks; a mocked profiler proves only that the mock was called. What has to hold is
that a real frame, pushed through the real worker thread, comes out the far side
having recorded every stage the profile line claims to report. That is what stops a
later edit from silently dropping a stage and leaving a table that still adds up
because the missing time lands in the residual.

Skipped, never failed, when rclpy / ultralytics / the .pt are absent (see conftest).
"""
import time
import uuid

import pytest


# Stages every frame must produce, regardless of whether anything was detected.
CORE_STAGES = {
    'queue_wait',   # backpressure: how long the frame waited for the worker
    'dropped',      # frames the drop-oldest queue threw away since the last flush
    'decode',       # cv_bridge / JPEG decode
    'detection',    # model wall time, tracker included
    'msg_build',    # create_detections_array as a whole
    'msg_pack',     # ... minus its instrumented sub-stages
    'pub_det',      # publishing the Detection2DArray consumers actually read
    'e2e_age',      # age of the data at publish time
    'frame_total',  # denominator for the share column, and the residual check
}

# Ultralytics' own split. Present whenever the model returned a results list.
SPEED_STAGES = {'det_pre', 'det_inf', 'det_post'}

# Recorded only when the corresponding work happens on that frame.
CONDITIONAL_STAGES = {
    'resize',         # resize_image and a size mismatch
    'track_over',     # detection minus the speed split
    'msg_plot',       # publish_debug_image or show_image
    'msg_maskcomp',   # ... and at least one detection carrying masks
    'msg_maskxy',     # publish_oriented_bbox and masks present
    'msg_axis',       # per detection with a mask outline
    'dbg_encode',
    'dbg_publish',
}

KNOWN_STAGES = CORE_STAGES | SPEED_STAGES | CONDITIONAL_STAGES


@pytest.fixture
def profiled_node(make_node, model_path):
    from autodriver_image_object_detection.single_stream_detector import SingleStreamDetector
    # Debug topics unique to this test: a subscriber left over from another test's
    # DDS participant would otherwise decide this one's render gate. See the note in
    # test_debug_image_gate._make_detector.
    tag = uuid.uuid4().hex[:8]
    return make_node(
        SingleStreamDetector,
        model_path=model_path,
        detection_image_topic=f'yolo/detection_image_{tag}',
        segmentation_image_topic=f'yolo/segmentation_image_{tag}',
        segmentation_mask_image_topic=f'yolo/segmentation_mask_image_{tag}',
        use_gpu=False,
        half_precision=False,
        profile=True,
        profile_log=False,
        # The node default is 10 discarded frames (the model's lazy init is a
        # startup cost, not a per-frame one); this test drives exactly one.
        profile_warmup=0,
        publish_debug_image=True,
        publish_oriented_bbox=True,
        track_2d=False,
    )


class TestStageCoverage:
    def test_every_core_stage_is_recorded(self, profiled_node, drive_one_frame):
        drive_one_frame(profiled_node)
        recorded = set(profiled_node.profiler._history)
        assert CORE_STAGES <= recorded, f'missing: {sorted(CORE_STAGES - recorded)}'

    def test_the_ultralytics_split_is_recorded(self, profiled_node, drive_one_frame):
        drive_one_frame(profiled_node)
        recorded = set(profiled_node.profiler._history)
        assert SPEED_STAGES <= recorded, f'missing: {sorted(SPEED_STAGES - recorded)}'

    def test_no_unknown_stage_appears(self, profiled_node, drive_one_frame):
        # A new stage is fine; a new stage nobody documented is how a profile line
        # grows columns whose meaning has to be reverse-engineered from the source.
        drive_one_frame(profiled_node)
        unknown = set(profiled_node.profiler._history) - KNOWN_STAGES
        assert not unknown, f'undocumented stages: {sorted(unknown)}'

    def test_the_debug_image_path_is_measured_when_it_runs(
            self, profiled_node, drive_one_frame, subscribe):
        # publish_debug_image=True is what the deployed launch sets, and the whole
        # point of the decomposition is being able to price it. Since the
        # subscriber gate landed, "enabled" is no longer enough to make the path
        # run -- a real subscriber has to exist, so attach one.
        subscribe(profiled_node, profiled_node.detection_image_pub)
        drive_one_frame(profiled_node)
        recorded = set(profiled_node.profiler._history)
        assert 'msg_plot' in recorded
        assert 'dbg_encode' in recorded
        assert 'dbg_publish' in recorded


class TestStageArithmetic:
    def test_the_parts_do_not_exceed_the_whole(self, profiled_node, drive_one_frame):
        """frame_total must bound the stages nested inside it.

        A decomposition whose parts outweigh the frame is double-counting, and the
        share column would then be meaningless. Only the top-level stages are summed:
        msg_pack and track_over are residuals of stages already counted, and
        queue_wait happened before the frame started.
        """
        drive_one_frame(profiled_node)
        hist = profiled_node.profiler._history
        total = hist['frame_total'][-1]
        nested = sum(hist[s][-1] for s in ('decode', 'detection', 'msg_build',
                                           'pub_det', 'dbg_encode', 'dbg_publish')
                     if hist.get(s))
        assert nested <= total + 1e-6

    def test_the_speed_split_does_not_exceed_the_model_wall_time(self, profiled_node, drive_one_frame):
        drive_one_frame(profiled_node)
        hist = profiled_node.profiler._history
        split = sum(hist[s][-1] for s in SPEED_STAGES)
        # Ultralytics' timers and ours are separate clocks; allow a small slack
        # rather than asserting an exact ordering on two independent measurements.
        assert split <= hist['detection'][-1] + 1.0

    def test_queue_wait_is_not_negative(self, profiled_node, drive_one_frame):
        drive_one_frame(profiled_node)
        assert profiled_node.profiler._history['queue_wait'][-1] >= 0.0


class TestProfilerDefaults:
    def test_warmup_defaults_to_ten_frames_on_a_node(self, make_node, model_path):
        from autodriver_image_object_detection.single_stream_detector import (
            SingleStreamDetector,
        )
        node = make_node(SingleStreamDetector, model_path=model_path,
                         use_gpu=False, half_precision=False, profile=True)
        assert node.profiler.warmup == 10


class TestProfilingIsOffByDefault:
    def test_a_default_node_records_nothing(self, make_node, model_path, make_image):
        from autodriver_image_object_detection.single_stream_detector import (
            SingleStreamDetector,
        )
        node = make_node(SingleStreamDetector, model_path=model_path,
                         use_gpu=False, half_precision=False)
        assert node.profiler.enabled is False
        node.image_callback(make_image(node))
        time.sleep(2.0)
        assert node.profiler._history == {}
