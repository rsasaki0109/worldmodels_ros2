"""Write parity cases: a head, a frame sequence, and what world_model_py predicts.

    python3 make_fixtures.py OUT_DIR [trained_head.npz ...]
    python3 make_fixtures.py OUT_DIR --jepa [weights.gguf]     # adds a JEPA case

Without extra heads, random-weight heads covering the options of OccupancyHead
are used (ROS-, torch- and download-free). The JEPA case needs ``pip install
cpp-jepa``; without weights it runs a tiny random ViT written here.
"""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "world_model_py"))

from world_model_py.adapters.base import Observation  # noqa: E402
from world_model_py.adapters.jepa import IJepaAdapter, JepaCppEncoder, PixelEncoder  # noqa: E402
from world_model_py.camera_model import CameraModel  # noqa: E402
from world_model_py.occupancy_head import OccupancyHead  # noqa: E402
from world_model_py.occupancy_labels import height_above_ground  # noqa: E402


def random_head(rng, *, grid, channels, hidden, dilations, prev_offsets, ego_dim, horizon,
                image_hw, kernel=5, features=3):
    h, w = image_hw
    head = OccupancyHead(
        camera=CameraModel.pinhole(w, h, w * 0.6, w * 0.6, w / 2, h * 0.4,
                                   position=(0.1, 0.0, 1.2), pitch=0.1),
        ch_mu=rng.uniform(0.3, 0.6, features),
        ch_comp=np.linalg.qr(rng.normal(size=(features, features)))[0][:, :channels],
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


def write_tiny_vit(path, rng, dim=32, layers=2, heads=4, patch=16, size=64):
    """A random ViT with a CLS token as a jepa.cpp file (GGUF v3, float32)."""
    def string(s):
        return struct.pack("<Q", len(s)) + s.encode()

    def value(v):
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        if isinstance(v, int):
            return struct.pack("<II", 4, v)
        if isinstance(v, float):
            return struct.pack("<If", 6, v)
        if isinstance(v, str):
            return struct.pack("<I", 8) + string(v)
        return struct.pack("<IIQ", 9, 6, len(v)) + struct.pack(f"<{len(v)}f", *v)

    meta = {
        "general.architecture": "jepa", "general.name": "tiny-random", "general.file_type": 0,
        "jepa.schema_version": 1, "jepa.family": "hfvit", "jepa.modality": "image",
        "jepa.enc.embed_dim": dim, "jepa.enc.n_layer": layers, "jepa.enc.n_head": heads,
        "jepa.enc.ffn_dim": 2 * dim, "jepa.enc.patch_size": patch, "jepa.enc.tubelet_size": 1,
        "jepa.enc.img_size": size, "jepa.enc.n_frames": 1, "jepa.enc.in_chans": 3,
        "jepa.enc.ln_eps": 1e-6, "jepa.enc.act": "gelu_erf", "jepa.enc.pos_type": "learned",
        "jepa.enc.cls_token": True, "jepa.enc.n_registers": 0, "jepa.enc.qkv_fused": True,
        "jepa.enc.layer_scale": False, "jepa.head.kind": "none",
        "jepa.pre.mean": [0.485, 0.456, 0.406], "jepa.pre.std": [0.229, 0.224, 0.225],
        "jepa.pre.resize_short": size * 8 // 7, "jepa.pre.crop": size,
        "jepa.pre.resample": "bicubic", "jepa.pre.resize_mode": "shortest_edge",
    }
    tensors = {}

    def add(name, *shape, scale=None):
        t = rng.normal(0, scale or 1 / np.sqrt(shape[-1]), shape) if scale != 0 else np.ones(shape)
        tensors[name] = t.astype("<f4")

    def linear(name, n_out, n_in):
        add(name + ".weight", n_out, n_in)
        add(name + ".bias", n_out, scale=0.1)

    def norm(name):
        add(name + ".weight", dim, scale=0)
        add(name + ".bias", dim, scale=0.1)

    linear("enc.patch_embed", dim, 3 * patch * patch)
    add("enc.cls_token", dim, scale=1.0)
    add("enc.pos_embed", 1 + (size // patch) ** 2, dim, scale=1.0)
    for i in range(layers):
        b = f"enc.blk.{i}."
        norm(b + "ln1")
        linear(b + "attn_qkv", 3 * dim, dim)
        linear(b + "attn_out", dim, dim)
        norm(b + "ln2")
        linear(b + "ffn_up", 2 * dim, dim)
        linear(b + "ffn_down", dim, 2 * dim)
    norm("enc.norm")

    head, body = b"", b""
    for k, v in meta.items():
        head += string(k) + value(v)
    for name, t in tensors.items():
        head += string(name) + struct.pack(f"<I{t.ndim}QIQ", t.ndim, *t.shape[::-1], 0, len(body))
        body += t.tobytes() + b"\0" * (-t.nbytes % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + head
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + body)


def write_jepa_case(out, weights=None):
    rng = np.random.default_rng(1)
    tol = 1e-2 if weights else 1e-4          # f16 kernels differ between CPU builds
    if weights is None:
        weights = os.path.join(out, "tiny.gguf")
        write_tiny_vit(weights, rng)
    enc = JepaCppEncoder(weights)
    shape = (90, 160, 3)
    frames = frames_like(rng, 6, shape)
    maps = enc.embed_map_batch(frames)
    head = random_head(rng, grid=(24, 24), channels=8, hidden=32, dilations=(1, 2),
                       prev_offsets=(1,), ego_dim=2, horizon=4, image_hw=shape[:2],
                       features=maps.shape[-1])
    # the statistics a fitted head has, so that the features matter
    head.ch_mu = maps.reshape(-1, maps.shape[-1]).mean(0)
    head.ch_std = ((maps - head.ch_mu) @ head.ch_comp).reshape(-1, 8).std(0) + 1e-6
    write_case(out, "jepa", head, frames, rng.uniform(-1, 1, (6, 2)), 0, enc, weights, tol)


def write_case(out, name, head, frames, egos, size, enc=None, weights="", tol=1e-5):
    path = os.path.join(out, name + ".head.npz")
    head.save(path)
    head = OccupancyHead.load(path)                          # what a user would run
    enc = enc or PixelEncoder(size)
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
                        egos=np.asarray(egos, np.float32), size=np.int32(size), tol=np.float64(tol),
                        weights=np.frombuffer(os.path.abspath(weights).encode() if weights
                                              else b"", np.uint8),
                        maps=np.stack(maps), proba=np.stack(probas), grids=np.stack(grids))


def write_ground_case(out):
    """A sloping floor with boxes, stray returns below it and empty places."""
    rng = np.random.default_rng(2)
    p = rng.uniform(-11, 9, (6000, 3))
    p = p[(p[:, 0] < 3) | (p[:, 1] > -2)]
    p[:, 2] = 0.1 * p[:, 0] - 0.05 * p[:, 1] + rng.normal(0, 0.02, len(p))
    box = (np.abs(p[:, 0] + 4) < 1.4) & (np.abs(p[:, 1] - 2) < 1.6)
    p[box, 2] += rng.uniform(0.2, 1.8, box.sum())
    stray = rng.random(len(p)) < 0.01
    p[stray, 2] -= 2.0
    far = np.array([[30.2, -20.7, 0.4], [30.3, -20.6, -3.0], [31.4, -20.1, 0.5], [32.1, -20.2, 0.6]])
    p = np.concatenate([p, far])
    ground = p[:, 2] - height_above_ground(p, max_slope=0.15)
    np.savez(os.path.join(out, "ground.npz"), points=p, ground=ground)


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
    if sys.argv[2:3] == ["--jepa"]:
        write_jepa_case(out, *sys.argv[3:4])
    elif sys.argv[2:]:
        from world_model_py.occupancy_sim import SimConfig, rollout_episode
        for i, path in enumerate(sys.argv[2:]):
            head = OccupancyHead.load(path)
            ep = rollout_episode(20, seed=900 + i, cfg=SimConfig(image_size=head.camera.width))
            egos = np.random.default_rng(i).uniform(-1, 1, (20, head.ego_dim)).astype(np.float32)
            write_case(out, f"trained{i}", head, ep.frames, egos, 64)
        return
    write_ground_case(out)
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
