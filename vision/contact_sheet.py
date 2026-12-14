#!/usr/bin/env python3
"""
Contact sheets of a vision training set made by gen_vision_data.py (for slides).

  python vision/contact_sheet.py <dataset dir> [--per_mode 4] [--out figs/train_data]

Writes:
  postures.png     one row per arm-posture mode (random / home / hover_cube / hover_tape), --per_mode images each
  occlusion.png    images where the cube or the tape is partly or fully hidden (occluders / gripper)
  variety.png      a grid of random images (arm colours, lighting, table, distractors)
Each tile is labelled with its mode and the cube / tape visibility; the true cube (red) and tape (yellow) centres
are marked unless --no_marks.
"""
import argparse, glob, json, os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--per_mode", type=int, default=4)
ap.add_argument("--n_occ", type=int, default=8)
ap.add_argument("--n_var", type=int, default=12)
ap.add_argument("--tile_w", type=int, default=480)
ap.add_argument("--out", default="figs/train_data")
ap.add_argument("--no_marks", action="store_true")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)

meta = json.load(open(os.path.join(a.data, "meta.json")))
modes = meta.get("modes", ["random", "home", "hover_cube", "hover_tape"])
L = {}
for f in sorted(glob.glob(os.path.join(a.data, "labels_*.npz"))):
    z = np.load(f)
    for k in z.files:
        L.setdefault(k, []).append(z[k])
L = {k: np.concatenate(v) for k, v in L.items()}
N = len(L["idx"])
print(f"{N} samples in {a.data}; posture modes:", dict(zip(modes, np.bincount(L["mode"], minlength=len(modes)).tolist())))
try:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
except OSError:
    font = ImageFont.load_default()


def tile(i, caption):
    fid = int(L["idx"][i])
    im = Image.open(os.path.join(a.data, "rgb", f"{fid:06d}.png")).convert("RGB")
    s = a.tile_w / im.width
    im = im.resize((a.tile_w, int(im.height * s)), Image.BILINEAR)
    dr = ImageDraw.Draw(im)
    if not a.no_marks:
        for key, col in (("cube", (230, 40, 40)), ("tape", (250, 210, 30))):
            u, v = L[f"{key}_uv"][i] * s
            if L[f"{key}_npix"][i] > 0:
                dr.ellipse([u - 7, v - 7, u + 7, v + 7], outline=col, width=3)
    dr.rectangle([0, 0, im.width, 30], fill=(0, 0, 0))
    dr.text((8, 3), caption, fill=(255, 255, 255), font=font)
    return im


def grid(tiles, cols, path):
    if not tiles:
        print("  (nothing for", path, ")"); return
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    G = Image.new("RGB", (cols * w + (cols - 1) * 6, rows * h + (rows - 1) * 6), (255, 255, 255))
    for k, t in enumerate(tiles):
        G.paste(t, ((k % cols) * (w + 6), (k // cols) * (h + 6)))
    G.save(path); print("  wrote", path)


vis = lambda i: f"cube {L['cube_vis'][i]:.0%} tape {L['tape_vis'][i]:.0%}"
tiles = []
for m, name in enumerate(modes):
    idx = np.flatnonzero(L["mode"] == m)
    for i in rng.choice(idx, min(a.per_mode, len(idx)), replace=False):
        tiles.append(tile(i, f"{name} | {vis(i)}"))
grid(tiles, a.per_mode, os.path.join(a.out, "postures.png"))

occ = np.flatnonzero((L["cube_vis"] < 0.6) | (L["tape_vis"] < 0.6) | (L.get("full_occ", np.zeros(N)) > 0))
sel = rng.choice(occ, min(a.n_occ, len(occ)), replace=False) if len(occ) else []
grid([tile(i, f"{modes[L['mode'][i]]} | {vis(i)}") for i in sel], 4, os.path.join(a.out, "occlusion.png"))

sel = rng.choice(N, min(a.n_var, N), replace=False)
grid([tile(i, f"{modes[L['mode'][i]]}") for i in sel], 4, os.path.join(a.out, "variety.png"))