#!/usr/bin/env python3
"""Render docs/occupancy_hero.webp: LeJEPA's predicted future occupancy on nuScenes.

Runs a trained head on camera frames, draws the predicted cells into the image
and in a top view. Predictions are drawn as they are, without smoothing.

    pip install cpp-jepa opencv-python-headless pillow
    python3 render_occupancy.py --nuscenes-root $NUSC --head occupancy_head_lejepa.npz \\
        --weights lejepa-vits16-pretrain-in1k-f16.gguf --out ../../docs/occupancy_hero.webp \\
        --clips scene-0067:18:58 scene-0001:92:150 scene-0043:48:88 scene-0033:128:172

Clip bounds count labelled samples (~12 Hz). Use scenes the head was not trained
on. The output contains nuScenes images, so it is CC BY-NC-SA 4.0, unlike the code.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "world_model_py"))
from world_model_py.adapters.jepa import JepaCppEncoder  # noqa: E402
from world_model_py.nuscenes_occ import NuScenesTables, SceneOccupancy  # noqa: E402
from world_model_py.occupancy_head import OccupancyHead  # noqa: E402
from world_model_py.occupancy_labels import BevGrid  # noqa: E402

W, H, SIDE = 1200, 675, 344                    # camera view, side panel
CELL_HEIGHT = 0.45                             # m; low, so that the boxes hide little
COLORS = np.array([(255, 72, 88), (255, 140, 60), (255, 205, 80), (90, 215, 255)], float)
GRAY = (150, 160, 180)


def draw_cells(img, proba, fov, threshold, P, grid):
    """Extrude every occupied cell, far to near, coloured by the first step that
    occupies it."""
    occ = (proba >= threshold) & fov
    first = np.where(occ.any(0), occ.argmax(0), -1)
    out, s = img.copy(), grid.resolution
    rows, cols = np.nonzero(first >= 0)
    for i in np.argsort(-cols):
        r, c = rows[i], cols[i]
        x0, y0 = grid.origin[0] + c * s + 0.04, grid.origin[1] + r * s + 0.04
        x1, y1 = x0 + s - 0.08, y0 + s - 0.08
        if x0 < 3.0:
            continue
        v = np.array([[x, y, z, 1.0] for z in (0, CELL_HEIGHT)
                      for x, y in ((x0, y0), (x0, y1), (x1, y1), (x1, y0))]) @ P.T
        if v[:, 2].min() < 0.3:
            continue
        q = np.round(v[:, :2] / v[:, 2:]).astype(np.int32)
        (u0, v0), (u1, v1) = np.maximum(q.min(0), 0), np.minimum(q.max(0) + 1, (W, H))
        if u1 <= u0 or v1 <= v0:
            continue
        color = COLORS[first[r, c]]
        fade = 1.0 - 0.45 * x0 / 24
        sure = (proba[:, r, c].max() - threshold) / max(1e-6, 1 - threshold)
        alpha = 0.22 + 0.33 * min(1.0, sure)
        roi, at = out[v0:v1, u0:u1], np.array([u0, v0])
        faces = roi.copy()
        for face, light in (([0, 3, 7, 4] if y0 > 0 else [1, 2, 6, 5], 0.55),
                            ([4, 5, 6, 7], 1.15), ([0, 1, 5, 4], 0.85)):
            cv2.fillConvexPoly(faces, q[face] - at,
                               np.clip(color * light * fade, 0, 255).tolist(), cv2.LINE_AA)
        cv2.addWeighted(faces, alpha, roi, 1 - alpha, 0, roi)
        cv2.polylines(roi, [q[[4, 5, 6, 7]] - at, q[[0, 1, 5, 4]] - at], True,
                      np.clip(color * 1.1, 0, 255).tolist(), 1, cv2.LINE_AA)
    return out


def top_view(proba, fov, threshold, size):
    k = size // fov.shape[0]
    m = np.full((*fov.shape, 3), (15, 18, 26), float)
    m[fov] = (30, 36, 50)
    for step in range(len(proba) - 1, -1, -1):
        m[(proba[step] >= threshold) & fov] = COLORS[step]
    im = np.kron(m[::-1, ::-1].transpose(1, 0, 2), np.ones((k, k, 1)))      # x up, y left
    im[::k] *= 0.8
    im[:, ::k] *= 0.8
    return Image.fromarray(im.astype(np.uint8))


def compose(camera, bev, dt, font):
    n = bev.width
    out = Image.new("RGBA", (W + SIDE, H), (11, 13, 19, 255))
    out.paste(Image.fromarray(camera), (0, 0))
    shade = Image.new("RGBA", out.size, (0, 0, 0, 0))
    ImageDraw.Draw(shade).rounded_rectangle((24, 24, 640, 124), 18, fill=(10, 12, 18, 183),
                                            outline=(255, 255, 255, 38))
    out = Image.alpha_composite(out, shade)
    x0, y0 = W + (SIDE - n) // 2, 150
    out.paste(bev, (x0, y0))
    d = ImageDraw.Draw(out)
    d.text((46, 34), "Camera in. The next 2 seconds out.", font=font("Bold", 33), fill="white")
    d.text((46, 81), "LeJEPA encoder → ROS 2 → Nav2 costmap", font=font("Medium", 25),
           fill=(170, 215, 255))
    d.text((x0, 40), "Future occupancy", font=font("Bold", 31), fill="white")
    d.text((x0, 84), "top view, 24 m ahead", font=font("Medium", 23), fill=GRAY)
    d.rounded_rectangle((x0 - 3, y0 - 3, x0 + n + 2, y0 + n + 2), 4, outline=(60, 70, 92))
    cx = x0 + n // 2
    d.polygon([(cx - 11, y0 + n - 2), (cx, y0 + n - 26), (cx + 11, y0 + n - 2)], fill="white")
    d.text((x0, y0 + n + 22), "occupied in", font=font("Medium", 23), fill=GRAY)
    for i, color in enumerate(COLORS):
        x, y = x0 + i % 2 * 146, y0 + n + 62 + i // 2 * 44
        d.rounded_rectangle((x, y, x + 28, y + 28), 6, fill=tuple(int(v) for v in color))
        d.text((x + 40, y + 14), f"{(i + 1) * dt:g} s", font=font("SemiBold", 25), fill="white",
               anchor="lm")
    return out.convert("RGB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nuscenes-root", required=True)
    ap.add_argument("--nuscenes-version", default="v1.0-trainval")
    ap.add_argument("--head", required=True)
    ap.add_argument("--weights", required=True, help="the .gguf file the head was trained on")
    ap.add_argument("--clips", nargs="+", required=True, help="SCENE:START:END ...")
    ap.add_argument("--fonts", default="/usr/share/fonts/opentype/inter", help="folder of Inter-*.otf")
    ap.add_argument("--out", required=True, help=".webp or .mp4")
    a = ap.parse_args()

    head, encoder = OccupancyHead.load(a.head), JepaCppEncoder(a.weights)
    rows, cols = head.grid_shape
    if head.horizon != len(COLORS):
        raise SystemExit(f"the legend is made for {len(COLORS)} steps, the head has {head.horizon}")
    grid = BevGrid(rows, cols, head.resolution, tuple(head.origin))
    tables, fov = NuScenesTables(a.nuscenes_root, a.nuscenes_version), head.fov_mask()

    def font(weight, size):
        return ImageFont.truetype(os.path.join(a.fonts, f"Inter-{weight}.otf"), size)

    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        for clip in a.clips:
            name, start, end = clip.split(":")
            scene = SceneOccupancy(tables, name, grid, horizon=head.horizon, dt=head.dt,
                                   image_width=head.camera.width)
            P = np.asarray(scene.camera_model(0).P, float).copy()
            P[:2] *= W / head.camera.width
            frames = scene.valid_indices()[int(start):int(end)]
            earlier = encoder.embed_map(scene.image(frames[0] - 1))
            for t in frames:
                fmap = encoder.embed_map(scene.image(t))
                proba, earlier = head.predict_proba(fmap, earlier, scene.ego_command(t)), fmap
                path = os.path.join(a.nuscenes_root, scene.cams[t]["filename"])
                img = np.asarray(Image.open(path).convert("RGB").resize((W, H), Image.LANCZOS))
                img = draw_cells(img, proba, fov, head.threshold, P, grid)
                bev = top_view(proba, fov, head.threshold, 288)
                compose(img, bev, head.dt, font).save(f"{tmp}/f{n:04d}.png")
                n += 1
            print(f"{clip}: {len(frames)} frames", flush=True)
        codec = (["-vf", "scale=960:-2:flags=lanczos,format=yuv420p", "-c:v", "libwebp_anim",
                  "-quality", "45", "-compression_level", "3", "-loop", "0"] if a.out.endswith(".webp")
                 else ["-vf", "scale=1200:-2:flags=lanczos,format=yuv420p", "-c:v", "libx264",
                       "-crf", "21", "-movflags", "+faststart"])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "12", "-i", f"{tmp}/f%04d.png",
                        *codec, a.out], check=True)


if __name__ == "__main__":
    main()
