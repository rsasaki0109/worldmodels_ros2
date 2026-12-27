"""Write parity cases: a head, a frame sequence, and what world_model_py predicts.

    python3 make_fixtures.py OUT_DIR [trained_head.npz ...]

Without extra heads, random-weight heads covering the options of OccupancyHead
are used (ROS-, torch- and download-free).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "world_model_py"))

from world_model_py.adapters.base import Observation  # noqa: E402
from world_model_py.adapters.jepa import IJepaAdapter, PixelEncoder  # noqa: E402
from world_model_py.camera_model import CameraModel  # noqa: E402
from world_model_py.occupancy_head import OccupancyHead  # noqa: E402


def random_head(rng, *, grid, channels, hidden, dilations, prev_offsets, ego_dim, horizon,
                image_hw, kernel=5):
    h, w = image_hw
    head = OccupancyHead(
        camera=CameraModel.pinhole(w, h, w * 0.6, w * 0.6, w / 2, h * 0.4,
                                   position=(0.1, 0.0, 1.2), pitch=0.1),
        ch_mu=rng.uniform(0.3, 0.6, 3),
        ch_comp=np.linalg.qr(rng.normal(size=(3, 3)))[0][:, :channels],
        ch_std=rng.uniform(0.1, 0.3, channels), layers=[], horizon=horizon, grid_shape=grid,
        resolution=0.25, origin=(0.0, -grid[0] * 0.125), dt=0.2, ego_dim=ego_dim, ego_scale=0.7,
        threshold=0.37, dilations=(1, *dilations, 1), prev_offsets=prev_offsets)

    def layer(cout, cin, k, gain=1.4):
        return (rng.normal(0, gain / np.sqrt(cin * k * k), (cout, cin, k, k)).astype(np.float32),
                rng.normal(0, 0.1, cout).astype(np.float32))

    head.layers = [layer(hidden, head.in_channels, 1)]
    head.layers += [layer(hidden, hidden, kernel) for _ in dilations]
    head.layers += [layer(horizon, hidden, 1, gain=4.0)]     # spread over 0..1
    return head


def write_case(out, name, head, frames, egos, size):
    path = os.path.join(out, name + ".head.npz")
    head.save(path)
    head = OccupancyHead.load(path)                          # what a user would run
    enc = PixelEncoder(size)
    adapter = IJepaAdapter(enc, occupancy_head=head)
    grids, probas, maps = [], [], []
    for frame, ego in zip(frames, egos):
        earlier = adapter._earlier_maps()
        fmap = enc.embed_map(frame)
        action = ego[None] if head.ego_dim else None
        probas.append(head.predict_proba(fmap, earlier, ego if head.ego_dim else None))
        maps.append(fmap)
        obs = Observation(image=frame, action_history=action)
        grids.append(np.stack(adapter.predict_future(obs, horizon=head.horizon).occupancy))
    np.savez_compressed(os.path.join(out, name + ".case.npz"), frames=frames,
                        egos=np.asarray(egos, np.float32), size=np.int32(size),
                        maps=np.stack(maps), proba=np.stack(probas), grids=np.stack(grids))


def frames_like(rng, n, shape):
    """Smooth random images that change over time."""
    h, w = shape[:2]
    c = shape[2] if len(shape) == 3 else 1
    yy, xx = np.mgrid[0:h, 0:w]
    phase = rng.uniform(0, 6, c)
    out = [np.stack([127 + 90 * np.sin(xx / 17 + phase[k] + 0.4 * t) * np.cos(yy / 11 - 0.3 * t)
                     for k in range(c)], -1) + rng.normal(0, 8, (h, w, c)) for t in range(n)]
    out = np.clip(np.stack(out), 0, 255).astype(np.uint8)
    return out if len(shape) == 3 else out[..., 0]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    if sys.argv[2:]:
        from world_model_py.occupancy_sim import SimConfig, rollout_episode
        for i, path in enumerate(sys.argv[2:]):
            head = OccupancyHead.load(path)
            ep = rollout_episode(20, seed=900 + i, cfg=SimConfig(image_size=head.camera.width))
            egos = np.random.default_rng(i).uniform(-1, 1, (20, head.ego_dim)).astype(np.float32)
            write_case(out, f"trained{i}", head, ep.frames, egos, 64)
        return
    rng = np.random.default_rng(0)
    cases = {
        # odd sizes on purpose: grid not a multiple of the 4-cell block, hidden
        # and horizon not a multiple of the 16-output panel
        "small": dict(grid=(13, 18), channels=3, hidden=21, dilations=(1, 1), prev_offsets=(1,),
                      ego_dim=2, horizon=8, shape=(96, 128, 3), size=64),
        "history": dict(grid=(24, 24), channels=2, hidden=32, dilations=(1, 2, 4),
                        prev_offsets=(1, 2, 4), ego_dim=2, horizon=17, shape=(100, 75, 4), size=32),
        "gray_upsampled": dict(grid=(16, 16), channels=3, hidden=16, dilations=(2,),
                               prev_offsets=(2,), ego_dim=0, horizon=3, shape=(40, 90), size=64),
    }
    for name, c in cases.items():
        shape, size = c.pop("shape"), c.pop("size")
        head = random_head(rng, image_hw=shape[:2], **c)
        egos = rng.uniform(-1, 1, (6, max(c["ego_dim"], 1)))
        write_case(out, name, head, frames_like(rng, 6, shape), egos, size)


if __name__ == "__main__":
    main()
