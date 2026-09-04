"""Tests for utils/profiling.py — StageProfiler accumulation, flush, and param plumbing."""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from autodriver_image_object_detection.utils.profiling import (  # noqa: E402
    StageProfiler,
    _percentile,
    apply_profiler_param,
    build_profile_msg,
)


class FakeClockTime:
    def __init__(self, seconds):
        self.nanoseconds = int(seconds * 1e9)


class FakeClock:
    def __init__(self):
        self.seconds = 0.0

    def now(self):
        return FakeClockTime(self.seconds)


class FakeLogger:
    def __init__(self):
        self.messages = []

    def info(self, msg):
        self.messages.append(msg)


class FakePublisher:
    def __init__(self):
        self.published = []

    def publish(self, msg):
        self.published.append(msg)


class FakeNode:
    """Enough of an rclpy Node for flush() — a clock and a logger."""

    def __init__(self):
        self.clock = FakeClock()
        self.logger = FakeLogger()

    def get_clock(self):
        return self.clock

    def get_logger(self):
        return self.logger


class FakeUltralyticsResult:
    def __init__(self, speed):
        self.speed = speed


class TestDisabledProfiler(unittest.TestCase):
    """When disabled, nothing is recorded and no output is produced."""

    def setUp(self):
        self.profiler = StageProfiler(enabled=False)
        self.node = FakeNode()

    def test_measure_is_a_noop(self):
        with self.profiler.measure('detection'):
            pass
        self.assertEqual(self.profiler._frame, {})
        self.assertEqual(self.profiler._history, {})

    def test_record_is_a_noop(self):
        self.profiler.record('detection', 12.0)
        self.assertEqual(self.profiler._frame, {})

    def test_flush_logs_nothing(self):
        self.profiler.record('detection', 12.0)
        self.profiler.flush(self.node)
        self.assertEqual(self.node.logger.messages, [])

    def test_record_speed_is_a_noop(self):
        self.profiler.record_speed([FakeUltralyticsResult(
            {'preprocess': 1.0, 'inference': 2.0, 'postprocess': 3.0})])
        self.assertEqual(self.profiler._frame, {})


class TestRecordAndMeasure(unittest.TestCase):

    def setUp(self):
        self.profiler = StageProfiler(enabled=True, log=False)

    def test_record_populates_the_frame_accumulator(self):
        self.profiler.record('detection', 12.0)
        self.assertEqual(self.profiler._frame, {'detection': 12.0})

    def test_repeated_records_sum_within_one_frame(self):
        self.profiler.record('projection', 1.0)
        self.profiler.record('projection', 2.5)
        self.assertAlmostEqual(self.profiler._frame['projection'], 3.5)

    def test_measure_records_a_positive_duration(self):
        with self.profiler.measure('detection'):
            sum(range(10000))
        self.assertIn('detection', self.profiler._frame)
        self.assertGreater(self.profiler._frame['detection'], 0.0)

    def test_measure_records_even_when_the_block_raises(self):
        with self.assertRaises(RuntimeError):
            with self.profiler.measure('detection'):
                raise RuntimeError('boom')
        self.assertIn('detection', self.profiler._frame)

    def test_stage_order_is_insertion_order(self):
        self.profiler.record('b', 1.0)
        self.profiler.record('a', 1.0)
        self.profiler.record('b', 1.0)
        self.assertEqual(self.profiler._order, ['b', 'a'])


class TestRecordSpeed(unittest.TestCase):

    def setUp(self):
        self.profiler = StageProfiler(enabled=True, log=False)

    def test_ultralytics_speed_dict_is_recorded_with_prefix(self):
        self.profiler.record_speed([FakeUltralyticsResult(
            {'preprocess': 1.0, 'inference': 2.0, 'postprocess': 3.0})])
        self.assertEqual(self.profiler._frame,
                         {'det_pre': 1.0, 'det_inf': 2.0, 'det_post': 3.0})

    def test_custom_prefix(self):
        self.profiler.record_speed(
            [FakeUltralyticsResult({'inference': 2.0})], prefix='seg')
        self.assertEqual(self.profiler._frame, {'seg_inf': 2.0})

    def test_missing_keys_are_skipped(self):
        self.profiler.record_speed([FakeUltralyticsResult({'inference': 2.0})])
        self.assertEqual(self.profiler._frame, {'det_inf': 2.0})

    def test_malformed_results_are_ignored(self):
        for bad in (None, [], [object()], [FakeUltralyticsResult('not-a-dict')]):
            with self.subTest(bad=bad):
                self.profiler.record_speed(bad)
        self.assertEqual(self.profiler._frame, {})


class TestFlush(unittest.TestCase):

    def setUp(self):
        self.node = FakeNode()

    def test_flush_commits_the_frame_into_history_and_clears_it(self):
        profiler = StageProfiler(enabled=True, log=False)
        profiler.record('detection', 12.0)
        profiler.flush(self.node)
        self.assertEqual(profiler._frame, {})
        self.assertEqual(list(profiler._history['detection']), [12.0])
        self.assertEqual(profiler._last['detection'], 12.0)

    def test_history_is_bounded_by_window(self):
        profiler = StageProfiler(enabled=True, log=False, window=3)
        for i in range(10):
            profiler.record('detection', float(i))
            profiler.flush(self.node)
        self.assertEqual(list(profiler._history['detection']), [7.0, 8.0, 9.0])

    def test_empty_frame_flush_does_nothing(self):
        profiler = StageProfiler(enabled=True, log=True)
        profiler.flush(self.node)
        self.assertEqual(self.node.logger.messages, [])
        self.assertEqual(profiler._history, {})

    def test_logging_is_throttled_by_log_interval(self):
        profiler = StageProfiler(enabled=True, log=True, log_interval=5.0)
        # First flush only seeds the timer; it must not log.
        profiler.record('detection', 10.0)
        profiler.flush(self.node)
        self.assertEqual(len(self.node.logger.messages), 0)

        self.node.clock.seconds = 1.0
        profiler.record('detection', 10.0)
        profiler.flush(self.node)
        self.assertEqual(len(self.node.logger.messages), 0)

        self.node.clock.seconds = 6.0
        profiler.record('detection', 20.0)
        profiler.flush(self.node)
        self.assertEqual(len(self.node.logger.messages), 1)
        self.assertIn('detection', self.node.logger.messages[0])

    def test_log_line_reports_mean_min_max_and_count(self):
        profiler = StageProfiler(enabled=True, log=False)
        for ms in (10.0, 20.0, 30.0):
            profiler.record('detection', ms)
            profiler.flush(self.node)
        stats = profiler._format_stats()
        self.assertIn('mean=20.00', stats)
        self.assertIn('min=10.00', stats)
        self.assertIn('max=30.00', stats)
        self.assertIn('n=3', stats)

    def test_publish_emits_one_message_per_flush(self):
        publisher = FakePublisher()
        profiler = StageProfiler(enabled=True, log=False, publish=True,
                                 publisher=publisher)
        profiler.record('detection', 12.0)
        profiler.record('projection', 3.0)
        profiler.flush(self.node)
        self.assertEqual(len(publisher.published), 1)
        msg = publisher.published[0]
        self.assertEqual([d.label for d in msg.layout.dim], ['detection', 'projection'])
        self.assertEqual(list(msg.data), [12.0, 3.0])

    def test_publish_disabled_emits_nothing(self):
        publisher = FakePublisher()
        profiler = StageProfiler(enabled=True, log=False, publish=False,
                                 publisher=publisher)
        profiler.record('detection', 12.0)
        profiler.flush(self.node)
        self.assertEqual(publisher.published, [])


class TestBuildProfileMsg(unittest.TestCase):

    def test_one_dim_per_stage_in_insertion_order(self):
        msg = build_profile_msg({'detection': 12.0, 'projection': 3.5})
        self.assertEqual([d.label for d in msg.layout.dim], ['detection', 'projection'])
        self.assertTrue(all(d.size == 1 and d.stride == 1 for d in msg.layout.dim))
        self.assertEqual(list(msg.data), [12.0, 3.5])

    def test_empty_input(self):
        msg = build_profile_msg({})
        self.assertEqual(len(msg.layout.dim), 0)
        self.assertEqual(len(msg.data), 0)


class TestApplyProfilerParam(unittest.TestCase):

    def setUp(self):
        self.profiler = StageProfiler(enabled=False, log=False, publish=False,
                                      log_interval=5.0)

    def test_known_params_are_applied(self):
        cases = [
            ('profile', True, 'enabled', True),
            ('profile_log', True, 'log', True),
            ('profile_publish', True, 'publish', True),
            ('profile_log_interval', 2.0, 'log_interval', 2.0),
        ]
        for name, value, attr, expected in cases:
            with self.subTest(name=name):
                self.assertTrue(apply_profiler_param(self.profiler, name, value))
                self.assertEqual(getattr(self.profiler, attr), expected)

    def test_unknown_param_is_not_handled(self):
        self.assertFalse(apply_profiler_param(self.profiler, 'conf_threshold', 0.5))

    def test_profile_window_is_not_live_reconfigurable(self):
        # window sizes the deques at construction; changing it live is not supported.
        self.assertFalse(apply_profiler_param(self.profiler, 'profile_window', 50))

    def test_values_are_coerced_to_their_declared_types(self):
        apply_profiler_param(self.profiler, 'profile', 1)
        self.assertIs(self.profiler.enabled, True)
        apply_profiler_param(self.profiler, 'profile_log_interval', 3)
        self.assertIsInstance(self.profiler.log_interval, float)


class TestPercentile(unittest.TestCase):
    """Nearest-rank percentile — no interpolation, always a real sample."""

    def test_single_value(self):
        self.assertEqual(_percentile([7.0], 95), 7.0)

    def test_p50_and_p95_are_actual_samples(self):
        vals = [float(i) for i in range(1, 101)]
        self.assertEqual(_percentile(vals, 50), 50.0)
        self.assertEqual(_percentile(vals, 95), 95.0)

    def test_input_order_does_not_matter(self):
        self.assertEqual(_percentile([30.0, 10.0, 20.0], 50), 20.0)

    def test_p95_of_a_short_window_is_the_max(self):
        # 3 samples: rank(95) rounds to 3, so p95 is the largest — the tail must
        # never read lower than a value actually seen.
        self.assertEqual(_percentile([1.0, 2.0, 9.0], 95), 9.0)


class TestRecordCounter(unittest.TestCase):
    """Counters flow through flush() but are formatted as counts, not durations."""

    def setUp(self):
        self.profiler = StageProfiler(enabled=True, log=False, publish=False)
        self.node = FakeNode()

    def test_counter_accumulates_within_a_frame(self):
        self.profiler.record_counter('dropped', 2)
        self.profiler.record_counter('dropped', 3)
        self.assertEqual(self.profiler._frame['dropped'], 5)

    def test_counter_is_reported_as_a_sum_not_a_mean(self):
        for n in (1, 2, 3):
            self.profiler.record_counter('dropped', n)
            self.profiler.flush(self.node)
        stats = self.profiler._format_stats()
        self.assertIn('dropped: sum=6 max=3 n=3', stats)
        self.assertNotIn('dropped: mean', stats)

    def test_counter_is_a_noop_when_disabled(self):
        disabled = StageProfiler(enabled=False)
        disabled.record_counter('dropped', 5)
        self.assertEqual(disabled._frame, {})
        self.assertEqual(disabled._counters, set())

    def test_zero_is_still_recorded(self):
        # A frame that dropped nothing must contribute a sample, or the mean drop
        # rate is computed over only the bad frames.
        self.profiler.record_counter('dropped', 0)
        self.profiler.flush(self.node)
        self.assertEqual(list(self.profiler._history['dropped']), [0])


class TestRecordDerived(unittest.TestCase):
    """A residual stage computed from other stages in the same frame."""

    def setUp(self):
        self.profiler = StageProfiler(enabled=True, log=False, publish=False)

    def test_residual_is_the_difference(self):
        self.profiler.record('detection', 100.0)
        self.profiler.record('det_pre', 10.0)
        self.profiler.record('det_inf', 60.0)
        self.profiler.record('det_post', 5.0)
        value = self.profiler.record_derived(
            'track_over', minuend='detection',
            subtrahends=('det_pre', 'det_inf', 'det_post'))
        self.assertAlmostEqual(value, 25.0)
        self.assertAlmostEqual(self.profiler._frame['track_over'], 25.0)

    def test_missing_subtrahend_records_nothing(self):
        # Ultralytics reports no speed dict when inference failed; a residual
        # computed from a partial frame would be pure fiction.
        self.profiler.record('detection', 100.0)
        self.assertIsNone(self.profiler.record_derived(
            'track_over', minuend='detection', subtrahends=('det_inf',)))
        self.assertNotIn('track_over', self.profiler._frame)

    def test_missing_minuend_records_nothing(self):
        self.assertIsNone(self.profiler.record_derived(
            'track_over', minuend='detection', subtrahends=()))
        self.assertNotIn('track_over', self.profiler._frame)

    def test_negative_residual_is_clamped_to_zero(self):
        # The wall clock and Ultralytics' own timers are separate measurements and
        # can disagree by microseconds; a negative duration is not reportable.
        self.profiler.record('detection', 10.0)
        self.profiler.record('det_inf', 10.5)
        value = self.profiler.record_derived(
            'track_over', minuend='detection', subtrahends=('det_inf',))
        self.assertEqual(value, 0.0)

    def test_is_a_noop_when_disabled(self):
        disabled = StageProfiler(enabled=False)
        self.assertIsNone(disabled.record_derived(
            'track_over', minuend='detection', subtrahends=()))


class TestRecordedThisFrame(unittest.TestCase):

    def test_reports_only_the_current_frame(self):
        profiler = StageProfiler(enabled=True, log=False, publish=False)
        self.assertFalse(profiler.recorded_this_frame('decode'))
        profiler.record('decode', 1.0)
        self.assertTrue(profiler.recorded_this_frame('decode'))
        profiler.flush(FakeNode())
        self.assertFalse(profiler.recorded_this_frame('decode'))


class TestWarmup(unittest.TestCase):
    """Discarding the first N frames — the model's lazy init is not a per-frame cost."""

    def setUp(self):
        self.node = FakeNode()

    def test_default_construction_discards_nothing(self):
        # A directly constructed profiler records what it is handed; only
        # setup_profiler applies the node-level default.
        profiler = StageProfiler(enabled=True, log=False)
        self.assertEqual(profiler.warmup, 0)
        profiler.record('decode', 5.0)
        profiler.flush(self.node)
        self.assertEqual(list(profiler._history['decode']), [5.0])

    def test_warmup_frames_are_not_committed(self):
        profiler = StageProfiler(enabled=True, log=False, warmup=2)
        for ms in (900.0, 800.0, 10.0, 12.0):
            profiler.record('decode', ms)
            profiler.flush(self.node)
        # The two startup outliers are gone; the steady state is what is reported.
        self.assertEqual(list(profiler._history['decode']), [10.0, 12.0])

    def test_a_warmup_frame_still_clears_the_accumulator(self):
        profiler = StageProfiler(enabled=True, log=False, warmup=1)
        profiler.record('decode', 900.0)
        profiler.flush(self.node)
        self.assertEqual(profiler._frame, {})

    def test_enabling_at_runtime_re_arms_the_warmup(self):
        profiler = StageProfiler(enabled=True, log=False, warmup=1)
        profiler.record('decode', 900.0)
        profiler.flush(self.node)          # consumes the warmup
        profiler.set_enabled(False)
        profiler.set_enabled(True)         # re-arms it
        profiler.record('decode', 900.0)
        profiler.flush(self.node)
        # record() registers the stage's deque eagerly, so the check is that
        # nothing was COMMITTED into it, not that the key is absent.
        self.assertEqual(list(profiler._history['decode']), [])

    def test_staying_enabled_does_not_re_arm(self):
        profiler = StageProfiler(enabled=True, log=False, warmup=1)
        profiler.record('decode', 900.0)
        profiler.flush(self.node)
        profiler.set_enabled(True)
        profiler.record('decode', 10.0)
        profiler.flush(self.node)
        self.assertEqual(list(profiler._history['decode']), [10.0])


class TestFormatStats(unittest.TestCase):
    """The aggregate line: tail percentiles and share of the whole frame."""

    def setUp(self):
        self.profiler = StageProfiler(enabled=True, log=False, publish=False)
        self.node = FakeNode()

    def _run(self, frames):
        for frame in frames:
            for stage, ms in frame.items():
                self.profiler.record(stage, ms)
            self.profiler.flush(self.node)

    def test_percentiles_are_reported(self):
        self._run([{'decode': float(i)} for i in range(1, 101)])
        stats = self.profiler._format_stats()
        self.assertIn('p50=50.00', stats)
        self.assertIn('p95=95.00', stats)

    def test_share_is_against_frame_total(self):
        self._run([{'decode': 25.0, 'frame_total': 100.0}] * 4)
        stats = self.profiler._format_stats()
        self.assertIn('decode:', stats)
        self.assertIn('share=25.0%', stats)
        # frame_total is its own denominator and reads 100%.
        self.assertIn('share=100.0%', stats)

    def test_stages_outside_the_frame_get_no_share(self):
        # queue_wait happens before the frame starts and e2e_age spans capture and
        # transport too, so neither is a fraction of frame_total. Printing one
        # produced a 141.9% column.
        self._run([{'queue_wait': 50.0, 'e2e_age': 300.0,
                    'decode': 25.0, 'frame_total': 100.0}] * 3)
        stats = self.profiler._format_stats()
        queue_col = stats.split('queue_wait:')[1].split('|')[0]
        age_col = stats.split('e2e_age:')[1].split('|')[0]
        self.assertNotIn('share=', queue_col)
        self.assertNotIn('share=', age_col)
        self.assertIn('share=25.0%', stats.split('decode:')[1].split('|')[0])

    def test_no_share_column_without_a_frame_total(self):
        self._run([{'decode': 25.0}] * 3)
        self.assertNotIn('share=', self.profiler._format_stats())

    def test_mean_min_max_are_still_reported(self):
        # The pre-existing columns are load-bearing for anyone reading old logs.
        self._run([{'decode': 10.0}, {'decode': 20.0}, {'decode': 30.0}])
        stats = self.profiler._format_stats()
        for expected in ('mean=20.00', 'min=10.00', 'max=30.00', 'n=3'):
            self.assertIn(expected, stats)


if __name__ == '__main__':
    unittest.main()
