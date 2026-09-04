"""Optional per-stage execution-time profiling for detection nodes.

Times named pipeline stages (e.g. detection inference, depth/pointcloud projection)
*in-node*, independent of whether a downstream message is actually published. This is
the reliable way to gauge compute cost when nodes only publish on fresh/valid data and
`ros2 topic hz` cannot distinguish "slow" from "nothing to publish this frame".

Everything is off by default and gated behind ROS2 parameters. When disabled, the
`measure()` context manager is a near-zero no-op.

ROS imports are kept lazy inside functions so this module stays importable from
non-ROS scripts.
"""
import time
from collections import deque
from contextlib import contextmanager


class StageProfiler:
    """Accumulate per-stage timings per frame, then commit/log/publish on flush().

    Typical use inside a node callback::

        with self.profiler.measure("detection"):
            self.detect_objects(image)
        self.profiler.record_speed(self.results)
        ...
        self.profiler.flush(self)

    `measure()` *adds* into the current frame's accumulator, so a stage invoked
    several times in a loop sums into a single per-frame sample. `flush()` commits
    each accumulated stage into a rolling window, optionally publishes the raw
    per-frame values, and optionally emits a throttled aggregate log line.
    """

    def __init__(self, enabled=False, log=True, publish=False,
                 log_interval=5.0, window=200, publisher=None, warmup=0):
        self.enabled = enabled
        self.log = log
        self.publish = publish
        self.log_interval = log_interval
        self.window = window
        self._publisher = publisher
        # Frames discarded before anything is committed. The first inference on a
        # fresh model pays lazy CUDA/graph init -- measured 3.5 s against a 190 ms
        # steady state on CPU here -- and one such sample moves the mean of a
        # 200-frame window by more than any optimisation this profile could
        # motivate. Discarding it is not hiding a cost: startup is a real cost, it
        # is just not the per-frame cost this table is about.
        # Defaults to 0 here so a directly constructed profiler records everything
        # it is given; `setup_profiler` is what applies the node default of 10.
        self.warmup = int(warmup)
        self._warmed = 0

        # rolling history of committed ms per stage
        self._history = {}
        # insertion order of stages (stable column order for the published array)
        self._order = []
        # current frame's accumulator: stage -> ms
        self._frame = {}
        # most-recent committed value per stage
        self._last = {}
        # stages recorded as integer counts rather than milliseconds
        self._counters = set()
        # stage used as the denominator for the share-of-frame column
        self._total_stage = 'frame_total'
        # Stages that are NOT components of frame_total, so a share of it would be
        # a meaningless fraction: queue_wait happens before the frame starts, and
        # e2e_age spans capture and transport as well. Measured 141.9% before this.
        self._no_share = {'queue_wait', 'e2e_age'}
        # last aggregate-log time, in seconds (node clock); set on first flush
        self._last_log_t = None

    # ------------------------------------------------------------ measurement

    @contextmanager
    def measure(self, stage):
        """Time the wrapped block and add elapsed ms into the current frame.

        Near-zero overhead when disabled (just yields).
        """
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, (time.perf_counter() - t0) * 1000.0)

    def record(self, stage, ms):
        """Add an externally measured value (ms) into the current frame accumulator."""
        if not self.enabled:
            return
        if stage not in self._history:
            self._history[stage] = deque(maxlen=self.window)
            self._order.append(stage)
        self._frame[stage] = self._frame.get(stage, 0.0) + float(ms)

    def record_counter(self, stage, n=1):
        """Add an integer count (not milliseconds) into the current frame.

        Counts flow through `flush()` and the rolling window exactly like a timing,
        but `_format_stats()` reports them as sum/max/n rather than as a duration
        with a share-of-frame column. Used for things like dropped frames, where a
        "mean of 0.4 ms" would be nonsense.
        """
        if not self.enabled:
            return
        self._counters.add(stage)
        self.record(stage, n)

    def recorded_this_frame(self, stage):
        """True if `stage` has a value in the frame currently being accumulated."""
        return stage in self._frame

    def record_derived(self, stage, *, minuend, subtrahends):
        """Record `minuend - sum(subtrahends)` from stages already in this frame.

        Returns None and records nothing if any named stage is missing from the
        current frame, so a partial frame cannot manufacture a bogus residual. The
        result is clamped at 0: the Ultralytics `speed` dict and our own wall clock
        are separate measurements and can disagree by microseconds.
        """
        if not self.enabled:
            return None
        if minuend not in self._frame:
            return None
        total = self._frame[minuend]
        for name in subtrahends:
            if name not in self._frame:
                return None
            total -= self._frame[name]
        value = max(0.0, total)
        self.record(stage, value)
        return value

    def record_speed(self, results, prefix="det"):
        """Record Ultralytics `Results.speed` (preprocess/inference/postprocess ms).

        Stored as `<prefix>_pre`, `<prefix>_inf`, `<prefix>_post`. Guards missing
        results/keys so it is safe to call unconditionally.
        """
        if not self.enabled or not results:
            return
        try:
            speed = results[0].speed
        except (IndexError, AttributeError, TypeError):
            return
        if not isinstance(speed, dict):
            return
        for key, suffix in (('preprocess', 'pre'), ('inference', 'inf'),
                            ('postprocess', 'post')):
            val = speed.get(key)
            if val is not None:
                self.record(f'{prefix}_{suffix}', val)

    # ------------------------------------------------------------ commit / output

    def flush(self, node):
        """Commit the current frame's accumulated stages, then publish/log.

        Should be called once at the end of every callback, regardless of whether
        the node published a 3D message.
        """
        if not self.enabled or not self._frame:
            self._frame = {}
            return

        if self._warmed < self.warmup:
            self._warmed += 1
            self._frame = {}
            return

        committed = {}
        for stage in self._order:
            if stage in self._frame:
                ms = self._frame[stage]
                self._history[stage].append(ms)
                self._last[stage] = ms
                committed[stage] = ms
        self._frame = {}

        if self.publish and self._publisher is not None and committed:
            self._publisher.publish(build_profile_msg(committed))

        if self.log:
            now = node.get_clock().now().nanoseconds * 1e-9
            if self._last_log_t is None:
                self._last_log_t = now
            elif now - self._last_log_t >= self.log_interval:
                self._last_log_t = now
                node.get_logger().info(self._format_stats())

    def _format_stats(self):
        # Denominator for the share column: the mean of the whole-frame stage, when
        # one is being recorded. Shares are what turn a table of durations into an
        # answer about where the time goes.
        total_hist = self._history.get(self._total_stage)
        total_mean = (sum(total_hist) / len(total_hist)) if total_hist else None

        parts = []
        for stage in self._order:
            hist = self._history.get(stage)
            if not hist:
                continue
            vals = list(hist)
            n = len(vals)
            if stage in self._counters:
                parts.append(f'{stage}: sum={sum(vals):.0f} max={max(vals):.0f} n={n}')
                continue
            mean = sum(vals) / n
            share = ''
            if total_mean and stage not in self._no_share:
                share = f' share={100.0 * mean / total_mean:.1f}%'
            parts.append(
                f'{stage}: mean={mean:.2f} p50={_percentile(vals, 50):.2f} '
                f'p95={_percentile(vals, 95):.2f} min={min(vals):.2f} '
                f'max={max(vals):.2f}{share} n={n}')
        return 'profile [ms] | ' + ' | '.join(parts)

    # ------------------------------------------------------------ live setters

    def set_enabled(self, value):
        # Re-arm the warmup on every transition into enabled: profiling switched on
        # at runtime is usually switched on right after a model or parameter change,
        # which is exactly when the next frame is an outlier again.
        if bool(value) and not self.enabled:
            self._warmed = 0
        self.enabled = bool(value)

    def set_log(self, value):
        self.log = bool(value)

    def set_publish(self, value):
        self.publish = bool(value)

    def set_log_interval(self, value):
        self.log_interval = float(value)


def _percentile(values, q):
    """Nearest-rank percentile of `values` (unsorted, non-empty). q in [0, 100]."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    # nearest-rank: the smallest value at or above q% of the samples
    rank = max(1, int(round(q / 100.0 * len(ordered))))
    return ordered[rank - 1]


def build_profile_msg(values):
    """Build a Float32MultiArray from {stage: ms}; layout.dim labels = stage names."""
    from std_msgs.msg import Float32MultiArray, MultiArrayDimension
    msg = Float32MultiArray()
    for stage, ms in values.items():
        dim = MultiArrayDimension()
        dim.label = stage
        dim.size = 1
        dim.stride = 1
        msg.layout.dim.append(dim)
        msg.data.append(float(ms))
    return msg


def setup_profiler(node, topic="~/profile"):
    """Declare profiling params on `node`, create the publisher, return a StageProfiler.

    Flat underscore param names (no dot-namespace) avoid clashes with the
    `tracker_2d.*` namespace:
      - `profile`              (bool,  False)  master on/off
      - `profile_log`          (bool,  True)   throttled aggregate log
      - `profile_publish`      (bool,  False)  per-frame Float32MultiArray topic
      - `profile_log_interval` (float, 5.0)    seconds between aggregate logs
      - `profile_window`       (int,   200)    rolling-window sample count
      - `profile_warmup`       (int,   10)     frames discarded before recording

    The Float32MultiArray publisher is always created (an idle publisher is
    negligible) so every flag stays runtime-toggleable.
    """
    from std_msgs.msg import Float32MultiArray

    def _declare(name, default):
        if not node.has_parameter(name):
            node.declare_parameter(name, default)
        return node.get_parameter(name).value

    enabled = _declare('profile', False)
    log = _declare('profile_log', True)
    publish = _declare('profile_publish', False)
    log_interval = _declare('profile_log_interval', 5.0)
    window = _declare('profile_window', 200)
    warmup = _declare('profile_warmup', 10)

    publisher = node.create_publisher(Float32MultiArray, topic, 10)
    return StageProfiler(
        enabled=enabled, log=log, publish=publish,
        log_interval=log_interval, window=window, publisher=publisher,
        warmup=warmup)


def apply_profiler_param(profiler, name, value):
    """Forward a single profile_* parameter change to `profiler`. Returns True if handled."""
    if name == 'profile':
        profiler.set_enabled(value)
    elif name == 'profile_log':
        profiler.set_log(value)
    elif name == 'profile_publish':
        profiler.set_publish(value)
    elif name == 'profile_log_interval':
        profiler.set_log_interval(value)
    else:
        return False
    return True
