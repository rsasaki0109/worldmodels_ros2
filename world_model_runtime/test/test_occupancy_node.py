"""occupancy_node over real topics: same grids as world_model_py on the same frames."""
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image

from world_model_msgs.msg import FutureOccupancy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "world_model_cpp", "test"))
import make_fixtures as fx  # noqa: E402  (also puts world_model_py on the path)

NODE = os.environ["OCCUPANCY_NODE"]
SHAPE = (96, 128, 3)


def image(frame, t, encoding="rgb8", pad=0):
    msg = Image()
    msg.header.stamp.sec = int(t)
    msg.header.stamp.nanosec = int(round((t - int(t)) * 1e9))
    msg.header.frame_id = "camera_optical"
    msg.height, msg.width = frame.shape[:2]
    msg.encoding = encoding
    msg.step = msg.width * 3 + pad
    if encoding == "bgr8":
        frame = frame[:, :, ::-1]
    rows = frame.reshape(msg.height, -1)
    msg.data = np.pad(rows, ((0, 0), (0, pad))).tobytes()
    return msg


# JEPA needs a world_model_cpp built with -DWORLD_MODEL_CPP_JEPA=ON and `pip install cpp-jepa`
jepa = pytest.param("jepa", marks=pytest.mark.skipif(
    not os.environ.get("WORLD_MODEL_TEST_JEPA"), reason="WORLD_MODEL_TEST_JEPA is not set"))


@pytest.fixture(params=["pixels", jepa])
def setup(request, tmp_path):
    rng = np.random.default_rng(3)
    model_id, encoder = "pixels", fx.PixelEncoder(64)
    if request.param == "jepa":
        model_id = str(tmp_path / "tiny.gguf")
        fx.write_tiny_vit(model_id, rng)
        encoder = fx.JepaCppEncoder(model_id)
    features = encoder.embed_map(np.zeros(SHAPE, np.uint8)).shape[-1]
    head = fx.random_head(rng, grid=(16, 20), channels=3, hidden=16, dilations=(1,),
                          prev_offsets=(1, 2), ego_dim=2, horizon=6, image_hw=SHAPE[:2],
                          features=features)
    path = str(tmp_path / "head.npz")
    head.save(path)
    rclpy.init()
    node = rclpy.create_node("tester")
    got = []
    node.create_subscription(FutureOccupancy, "/world_model_runtime/future_occupancy", got.append, 10)
    pub = node.create_publisher(Image, "/image", 10)
    cmd = node.create_publisher(Twist, "/cmd_vel", 10)
    proc = subprocess.Popen([NODE, "--ros-args", "-p", f"occupancy_head:={path}", "-p", f"model_id:={model_id}",
                             "-p", "min_period:=0.2", "-p", "horizon:=4"])

    def wait(cond, timeout=20.0):
        end = time.time() + timeout
        while not cond() and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        return cond()

    assert wait(lambda: pub.get_subscription_count() and cmd.get_subscription_count()
                and node.count_publishers("/world_model_runtime/future_occupancy"))
    wait(lambda: False, 0.5)
    yield fx.OccupancyHead.load(path), encoder, rng, pub, cmd, got, wait
    proc.terminate()
    proc.wait(10)
    node.destroy_node()
    rclpy.shutdown()


def test_matches_python_and_keeps_the_frame_spacing(setup):
    head, encoder, rng, pub, cmd, got, wait = setup
    adapter = fx.IJepaAdapter(encoder, occupancy_head=head)
    frames = fx.frames_like(rng, 5, SHAPE)
    twist = Twist()
    twist.linear.x, twist.angular.z = 0.6, -0.3
    cmd.publish(twist)
    wait(lambda: False, 0.5)

    def check(msg, frame):
        obs = fx.Observation(image=frame, action_history=np.float32([[0.6, -0.3]]))
        want = np.stack(adapter.predict_future(obs, horizon=4).occupancy)
        have = np.stack([np.asarray(g.data, np.int8).reshape(g.info.height, g.info.width)
                         for g in msg.grids])
        assert have.shape == want.shape == (4, 16, 20)
        assert np.abs(have.astype(int) - want).max() <= 1    # x.5 may round either way
        assert (have != want).mean() < 0.005

    for i, frame in enumerate(frames):
        t = 10.0 + 0.2 * i
        pub.publish(image(frame, t, ("rgb8", "bgr8")[i % 2], pad=4 * (i % 3)))
        assert wait(lambda: len(got) == i + 1), f"no prediction for frame {i}"
        check(got[-1], frame)
        pub.publish(image(255 - frame, t + 0.1))             # too early: must be ignored
        wait(lambda: False, 0.2)
        assert len(got) == i + 1

    m = got[0]
    assert m.header.frame_id == "base_link" and m.header.stamp.sec == 10
    assert m.dt == pytest.approx(head.dt)
    info = m.grids[0].info
    assert (info.origin.position.x, info.origin.position.y) == pytest.approx(head.origin)
    assert info.resolution == pytest.approx(head.resolution)

    # a restarted bag / simulation: earlier frames no longer count
    adapter.reset()
    pub.publish(image(frames[0], 1.0))
    assert wait(lambda: len(got) == len(frames) + 1)
    check(got[-1], frames[0])

    # an unusable image is skipped, not fatal
    bad = image(frames[1], 2.0)
    bad.data = bad.data[:100]
    pub.publish(bad)
    wait(lambda: False, 0.3)
    pub.publish(image(frames[1], 3.0))
    assert wait(lambda: len(got) == len(frames) + 2)
    check(got[-1], frames[1])


def test_refuses_a_missing_head():
    r = subprocess.run([NODE, "--ros-args", "-p", "occupancy_head:=/nonexistent.npz"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode != 0
    assert "nonexistent" in r.stderr


def test_refuses_an_encoder_the_head_was_not_trained_on(tmp_path):
    path = str(tmp_path / "head.npz")
    fx.random_head(np.random.default_rng(0), grid=(8, 8), channels=3, hidden=8, dilations=(1,),
                   prev_offsets=(1,), ego_dim=2, horizon=2, image_hw=SHAPE[:2],
                   features=16).save(path)
    for model_id, message in (("pixels", "not trained on this encoder"),
                              ("/nonexistent.gguf", "jepa"), ("ijepa", "runtime_node")):
        r = subprocess.run([NODE, "--ros-args", "-p", f"occupancy_head:={path}",
                            "-p", f"model_id:={model_id}"],
                           capture_output=True, text=True, timeout=30)
        assert r.returncode != 0
        assert message in r.stderr.lower()
