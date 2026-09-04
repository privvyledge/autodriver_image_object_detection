"""Fixtures for the node-level tests.

Unlike `test/`, these construct *real* ROS 2 nodes: they need `rclpy`, `ultralytics`
and a `.pt` weights file, and they take a few seconds each. They are skipped —
never failed — when any of that is missing, so `python3 -m pytest test/ -q` stays
green and fast on a machine without a ROS install.

Each test gets its own rclpy context. Node classes here take no constructor
arguments and do not forward `parameter_overrides`, so the only way to influence a
node's parameters is the global `--ros-args -p name:=value` set at `rclpy.init()`
time — hence one init/shutdown per test rather than a session-scoped context.
"""
import os

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MODEL_PATH = os.path.join(REPO_ROOT, 'yolo11n-seg.pt')

try:
    import rclpy  # noqa: F401
    _MISSING = None
except ImportError as e:  # pragma: no cover - environment dependent
    _MISSING = f'rclpy not importable: {e}'

if _MISSING is None:
    try:
        import ultralytics  # noqa: F401
    except ImportError as e:  # pragma: no cover - environment dependent
        _MISSING = f'ultralytics not importable: {e}'


def _fmt(value):
    """Render a Python value the way the ROS 2 `-p name:=value` CLI expects."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (list, tuple)):
        return '[' + ','.join(str(v) for v in value) + ']'
    return str(value)


@pytest.fixture
def make_node():
    """Yield ``make(node_cls, **param_overrides) -> node``.

    Brings up a fresh rclpy context with the given parameter overrides, builds the
    node, and tears both down afterwards. One node per test.
    """
    if _MISSING is not None:
        pytest.skip(_MISSING)

    import rclpy

    state = {'inited': False, 'node': None}

    def make(node_cls, **overrides):
        assert state['node'] is None, 'make_node builds one node per test'
        args = ['--ros-args']
        for key, value in overrides.items():
            args += ['-p', f'{key}:={_fmt(value)}']
        rclpy.init(args=args)
        state['inited'] = True
        state['node'] = node_cls()
        return state['node']

    yield make

    node = state['node']
    if node is not None:
        # A TransformListener(spin_thread=True) owns a background executor that raises
        # ExternalShutdownException out of its thread if rclpy.shutdown() beats it.
        listener = getattr(node, 'tf_listener', None)
        executor = getattr(listener, 'executor', None)
        if executor is not None:
            executor.shutdown()
        node.destroy_node()
    if state['inited']:
        rclpy.shutdown()


@pytest.fixture
def model_path():
    """Absolute path to the .pt weights the node tests load."""
    if _MISSING is not None:
        pytest.skip(_MISSING)
    if not os.path.exists(MODEL_PATH):
        pytest.skip(f'{MODEL_PATH} not present')
    return MODEL_PATH


# --------------------------------------------------------------- shared drivers
# These live here rather than in a test module because more than one module needs
# them and `test/integration` has no `__init__.py`, so a cross-module import would
# depend on pytest's sys.path insertion.

@pytest.fixture
def make_image():
    """``make_image(node, width=320, height=256)`` -> a stamped bgr8 Image."""
    def make(node, width=320, height=256):
        import numpy as np
        from sensor_msgs.msg import Image
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        msg = Image()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = 'camera'
        msg.height = height
        msg.width = width
        msg.encoding = 'bgr8'
        msg.is_bigendian = 0
        msg.step = width * 3
        msg.data = frame.tobytes()
        return msg
    return make


@pytest.fixture
def drive_one_frame(make_image):
    """``drive_one_frame(node)`` -- push one frame through the real worker thread.

    Waits for the frame to be COMMITTED (a new `frame_total` sample), not merely
    accepted, so a test can assert on what the profiler recorded. Driving more than
    one frame is fine: each call waits for the count to advance.
    """
    import time

    def drive(node, timeout=90.0):
        before = len(node.profiler._history.get('frame_total', ()))
        node.image_callback(make_image(node))
        deadline = time.time() + timeout
        while time.time() < deadline:
            if len(node.profiler._history.get('frame_total', ())) > before:
                return
            time.sleep(0.05)
        pytest.fail('the inference worker never committed a frame')
    return drive


@pytest.fixture
def subscribe():
    """``subscribe(node, pub)`` -- attach a real subscriber and wait for the match.

    Discovery happens in the middleware's own threads, so no spinning is required,
    but it is not instant either: asserting on the count without waiting flakes.
    """
    import time

    def attach(node, pub, timeout=15.0):
        node.create_subscription(pub.msg_type, pub.topic_name, lambda _msg: None, 1)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if pub.get_subscription_count() > 0:
                return
            time.sleep(0.05)
        pytest.fail(f'no subscriber match on {pub.topic_name} within {timeout}s')
    return attach
