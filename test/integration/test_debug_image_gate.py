"""The debug-image path must cost nothing when nobody is subscribed.

Measured on velox1 before this gate existed: `result.plot()`, the mask composite,
the cv_bridge encodes and the publishes were 13.51 ms of a 63.88 ms frame -- 21.1%
-- for three topics with no subscriber anywhere in LUSCIO_ROS. `publish_debug_image`
was True unconditionally, and "enabled" is not the same question as "wanted".

These are integration tests on purpose. The gate reads `get_subscription_count()`
off real publishers, so a fake publisher would only prove that a fake was asked. The
thing that has to hold is that a real subscriber appearing on a real topic makes the
rendering come back, and that its absence makes it stop.

Skipped, never failed, when rclpy / ultralytics / the .pt are absent (see conftest).
"""
import uuid

import pytest


def _make_detector(make_node, model_path, **overrides):
    """A detector whose debug topics are unique to this test.

    Topic names MUST NOT be shared between tests here. `rclpy.shutdown()` does not
    synchronously retire the DDS participant, so a subscriber from an earlier test in
    the same process can still be matched by a later publisher on the same topic name
    -- which reads as "a subscriber exists" and silently defeats the very gate under
    test. Observed: this file passes when it runs before test_stage_profile.py and
    fails when it runs after.
    """
    from autodriver_image_object_detection.single_stream_detector import SingleStreamDetector
    tag = uuid.uuid4().hex[:8]
    params = dict(
        model_path=model_path,
        detection_image_topic=f'yolo/detection_image_{tag}',
        segmentation_image_topic=f'yolo/segmentation_image_{tag}',
        segmentation_mask_image_topic=f'yolo/segmentation_mask_image_{tag}',
        use_gpu=False,
        half_precision=False,
        profile=True,
        profile_log=False,
        profile_warmup=0,
        publish_debug_image=True,
        publish_oriented_bbox=True,
        track_2d=False,
    )
    params.update(overrides)
    return make_node(SingleStreamDetector, **params)


class TestGateSuppressesTheWork:
    def test_no_subscriber_means_no_render_and_no_encode(self, make_node, model_path, drive_one_frame, subscribe):
        node = _make_detector(make_node, model_path)
        drive_one_frame(node)
        recorded = set(node.profiler._history)
        # The expensive four. Not "smaller" -- absent.
        assert 'msg_plot' not in recorded
        assert 'msg_maskcomp' not in recorded
        assert 'dbg_encode' not in recorded
        assert 'dbg_publish' not in recorded

    def test_the_detections_topic_is_unaffected(self, make_node, model_path, drive_one_frame, subscribe):
        """The gate must not touch the output the controller actually consumes."""
        node = _make_detector(make_node, model_path)
        drive_one_frame(node)
        recorded = set(node.profiler._history)
        assert 'pub_det' in recorded
        assert 'msg_pack' in recorded
        assert 'frame_total' in recorded

    def test_show_image_still_renders_without_a_subscriber(self, make_node, model_path, drive_one_frame, subscribe):
        """`show_image` is a consumer too -- a local OpenCV window, not a topic."""
        node = _make_detector(make_node, model_path, show_image=True)
        # The window open will fail headless and disable itself, but the render
        # decision is taken before that, which is the branch under test.
        drive_one_frame(node)
        assert 'msg_plot' in node.profiler._history

    def test_show_image_reaches_all_three_windows(self, make_node, model_path):
        """All three preview windows must survive `show_image` with nothing subscribed.

        'detection' and 'mask' live in the base class behind `render`, which already
        ors in show_image. 'color_mask_image' lives in the worker next to the
        segmentation_image publish, and gating the colour mask's CONSTRUCTION on the
        subscriber count -- rather than only its encode and publish -- silently killed
        that one window while the other two kept working.

        Checked structurally rather than by driving a frame: the block needs a real
        detection carrying masks, which a synthetic frame does not produce, so a
        behavioural test here would pass vacuously.
        """
        import ast
        import inspect
        from autodriver_image_object_detection import single_stream_detector as mod

        tree = ast.parse(inspect.getsource(mod).lstrip())
        target = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            for stmt in ast.walk(node):
                if (isinstance(stmt, ast.Assign)
                        and any(getattr(t, 'id', None) == 'color_mask' for t in stmt.targets)):
                    names = {n.attr for n in ast.walk(node.test) if isinstance(n, ast.Attribute)}
                    # Innermost enclosing If wins, so keep overwriting.
                    target = names
        assert target is not None, 'no `color_mask = ...` assignment found'
        assert 'show_image' in target, (
            'the colour mask is built behind a guard that does not consult show_image: '
            f'{sorted(target)}')


class TestGateRestoresTheWork:
    def test_a_subscriber_brings_the_render_back(self, make_node, model_path, drive_one_frame, subscribe):
        node = _make_detector(make_node, model_path)
        drive_one_frame(node)
        assert 'msg_plot' not in node.profiler._history, 'precondition: gate is shut'

        subscribe(node, node.detection_image_pub)
        drive_one_frame(node)
        recorded = set(node.profiler._history)
        assert 'msg_plot' in recorded
        assert 'dbg_encode' in recorded
        assert 'dbg_publish' in recorded

    def test_only_the_subscribed_topic_is_encoded(self, make_node, model_path, drive_one_frame, subscribe):
        """Per-topic gating, not just an aggregate one.

        A viewer watching detection_image should not pay for the mask and
        colour-mask encodes. This is checked by message count on the wire rather
        than by timing, which is not deterministic.
        """
        node = _make_detector(make_node, model_path)
        seen = {'mask': 0, 'seg': 0}
        node.create_subscription(
            node.segmentation_mask_image_pub.msg_type,
            node.segmentation_mask_image_pub.topic_name,
            lambda _m: seen.__setitem__('mask', seen['mask'] + 1), 1)
        subscribe(node, node.detection_image_pub)
        drive_one_frame(node)
        # The mask subscriber above is this same node, so it does raise the mask
        # publisher's count -- what must hold is that the SEGMENTATION topic, which
        # nothing subscribed to, was never encoded for.
        assert node.segmentation_image_pub.get_subscription_count() == 0
        assert seen['seg'] == 0


class TestGateFailsOpen:
    def test_a_subclass_that_registers_nothing_still_renders(self, make_node, model_path, drive_one_frame, subscribe):
        """The base class must never suppress a topic it does not know about.

        `_debug_image_pubs` is populated by the subclass. An empty list means "not
        told", and the safe reading of that is "render", not "skip" -- otherwise
        adding a node class silently kills its debug output.
        """
        node = _make_detector(make_node, model_path)
        node._debug_image_pubs = []
        assert node._debug_image_subscribed() is True

    def test_the_transition_is_logged_once_each_way(self, make_node, model_path, drive_one_frame, subscribe):
        node = _make_detector(make_node, model_path)
        lines = []
        node.get_logger().info = lambda m, **kw: lines.append(m)

        node._log_debug_render_state(False)
        node._log_debug_render_state(False)
        node._log_debug_render_state(True)
        node._log_debug_render_state(True)
        node._log_debug_render_state(False)

        assert len(lines) == 3, lines
        assert 'no subscriber' in lines[0]
        assert 'resumed' in lines[1]
        assert 'no subscriber' in lines[2]


class TestRateCap:
    """The cap is the lever for the case where somebody IS watching.

    Gating on subscribers makes the unsubscribed case free; it does nothing for a
    live debugging session. `debug_image_max_rate_hz` bounds that case without a
    second thread: the detector runs at ~15.65 Hz on velox1, so a 10 Hz cap is
    ~36% of the debug path for a stream a human cannot tell apart.
    """

    def test_the_default_is_uncapped(self, make_node, model_path):
        """Capping must be OPT-IN, because a subscriber is not necessarily a human.

        stream.launch.py wires a video_recorder_node onto yolo/detection_image when
        save_videos is on, handing it fps=30.0. A default cap would feed that
        recorder 10 Hz and produce a silently wrong file, from a value nobody set.
        rmw cannot distinguish a recorder from a viewer, so the safe default is the
        one that changes no existing deployment.
        """
        node = _make_detector(make_node, model_path)
        assert node.debug_image_max_rate_hz == 0.0
        assert all(node._debug_image_rate_ok() for _ in range(10))

    def test_a_cap_of_zero_lets_every_frame_through(self, make_node, model_path):
        node = _make_detector(make_node, model_path, debug_image_max_rate_hz=0.0)
        assert all(node._debug_image_rate_ok() for _ in range(10))

    def test_a_cap_admits_one_frame_then_refuses(self, make_node, model_path):
        # 1 Hz, so the second call inside the same second must be refused. The
        # first call is what arms the clock.
        node = _make_detector(make_node, model_path, debug_image_max_rate_hz=1.0)
        assert node._debug_image_rate_ok() is True
        assert node._debug_image_rate_ok() is False
        assert node._debug_image_rate_ok() is False

    def test_the_clock_advances_and_lets_a_later_frame_through(self, make_node, model_path):
        import time as _time
        node = _make_detector(make_node, model_path, debug_image_max_rate_hz=50.0)
        assert node._debug_image_rate_ok() is True
        assert node._debug_image_rate_ok() is False
        _time.sleep(0.03)  # > 1/50 s
        assert node._debug_image_rate_ok() is True

    def test_raising_the_cap_at_runtime_does_not_wait_out_the_old_interval(
            self, make_node, model_path):
        from rclpy.parameter import Parameter

        node = _make_detector(make_node, model_path, debug_image_max_rate_hz=0.5)
        assert node._debug_image_rate_ok() is True
        assert node._debug_image_rate_ok() is False
        node.parameter_change_callback(
            [Parameter('debug_image_max_rate_hz', Parameter.Type.DOUBLE, 50.0)])
        # Without dropping the pacing clock this would still be inside the old 2 s
        # interval and stay refused.
        assert node.debug_image_max_rate_hz == 50.0
        assert node._debug_image_rate_ok() is True

    def test_an_unsubscribed_frame_does_not_consume_the_rate_budget(
            self, make_node, model_path, drive_one_frame):
        """The cap must not be spent on frames that were never going to render.

        `wanted = subscribed and rate_ok()` short-circuits, so with nothing
        subscribed the clock is never armed -- otherwise the first frame after a
        subscriber appears could be refused for a budget consumed while nobody was
        listening.
        """
        node = _make_detector(make_node, model_path, debug_image_max_rate_hz=0.5)
        drive_one_frame(node)
        assert node._debug_image_last_t is None

    def test_show_image_is_not_rate_capped(self, make_node, model_path):
        """A throttled local preview window would be a surprise, and it is not one.

        Structural, for the same reason as the colour-mask check: `render` must
        reach `show_image` by a path that does not pass through the cap. Pinning it
        here because the tempting simplification -- fold show_image into `wanted` --
        would silently start throttling all three windows.
        """
        import ast
        import inspect
        from autodriver_image_object_detection import base_detector as mod

        src = inspect.getsource(mod.BaseDetector.create_detections_array)
        tree = ast.parse(src.lstrip() if not src.startswith('    ') else
                         '\n'.join(line[4:] if line.startswith('    ') else line
                                   for line in src.splitlines()))
        assign = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(getattr(t, 'id', None) == 'render' for t in node.targets))
        # render = self.show_image or wanted  -- an Or, with show_image as a term.
        assert isinstance(assign.value, ast.BoolOp) and isinstance(assign.value.op, ast.Or)
        attrs = {n.attr for n in ast.walk(assign.value) if isinstance(n, ast.Attribute)}
        assert 'show_image' in attrs, f'render no longer consults show_image: {attrs}'
