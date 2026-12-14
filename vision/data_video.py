#!/usr/bin/env python3
"""
Video of a vision training set made by gen_vision_data.py (for slides).

  python vision/data_video.py vision/data/vis2_camA_train --out figs/train_data.mp4
  python vision/data_video.py vision/data/vis2_camA_train --pairs --out figs/train_pairs.mp4

default : a slideshow of random training images (arm colour / posture / lighting / occluders / distractors),
          each labelled with its posture mode and the cube / tape visibility
--pairs : side by side, the SAME scene rendered with two different arm appearances (datasets made with --pairs):
          same cube and tape, same answer -> the encoder learns to ignore the arm
True cube (red) and tape (yellow) centres are marked unless --no_marks. Needs ffmpeg.
"""
import argparse, glob, json, os, shutil, subprocess, tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--out", default="figs/train_data.mp4")
ap.add_argument("--n", type=int, default=40, help="images (or pairs)")
ap.add_argument("--fps", type=float, default=2.0, help="images per second")
ap.add_argument("--width", type=int, default=960, help="width of one image in the video")
ap.add_argument("--pairs", action="store_true")
ap.add_argument("--no_marks", action="store_true")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
FFMPEG = shutil.which("ffmpeg")
if FFMPEG is None:
    try:
        import imageio_ffmpeg                      # pip install imageio-ffmpeg: bundles its own ffmpeg binary
        FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found: pip install imageio-ffmpeg   (or conda install -c conda-forge ffmpeg)")

meta = json.load(open(os.path.join(a.data, "meta.json")))
modes = meta.get("modes", ["random", "home", "hover_cube", "hover_tape"])
L = {}
for f in sorted(glob.glob(os.path.join(a.data, "labels_*.npz"))):
    z = np.load(f)
    for k in z.files:
        L.setdefault(k, []).append(z[k])
L = {k: np.concatenate(v) for k, v in L.items()}
row = {int(f): i for i, f in enumerate(L["idx"])}
try:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(a.width / 40))
except OSError:
    font = ImageFont.load_default()


def tile(i, caption):
    im = Image.open(os.path.join(a.data, "rgb", f"{int(L['idx'][i]):06d}.png")).convert("RGB")
    s = a.width / im.width
    im = im.resize((a.width, int(im.height * s)), Image.BILINEAR)
    dr = ImageDraw.Draw(im)
    if not a.no_marks:
        for key, col in (("cube", (230, 40, 40)), ("tape", (250, 210, 30))):
            if L[f"{key}_npix"][i] > 0:
                u, v = L[f"{key}_uv"][i] * s
                r = a.width / 70
                dr.ellipse([u - r, v - r, u + r, v + r], outline=col, width=4)
    bar = int(a.width / 22)
    dr.rectangle([0, 0, im.width, bar], fill=(0, 0, 0))
    dr.text((10, bar * 0.12), caption, fill=(255, 255, 255), font=font)
    return im


vis = lambda i: f"cube {L['cube_vis'][i]:.0%}  tape {L['tape_vis'][i]:.0%}"
frames = []
if a.pairs:
    if "variant" not in L or (L["variant"] < 0).all():
        raise SystemExit("this dataset was not made with --pairs")
    scenes = np.unique(L["scene"][L["variant"] == 0])
    for sc in rng.choice(scenes, min(a.n, len(scenes)), replace=False):
        i0, i1 = row.get(2 * int(sc)), row.get(2 * int(sc) + 1)
        if i0 is None or i1 is None:
            continue
        t0, t1 = tile(i0, f"scene {sc} · arm look A · {modes[L['mode'][i0]]}"), tile(i1, f"scene {sc} · arm look B · {modes[L['mode'][i1]]}")
        F = Image.new("RGB", (t0.width * 2 + 8, t0.height), (255, 255, 255))
        F.paste(t0, (0, 0)); F.paste(t1, (t0.width + 8, 0))
        frames.append(F)
else:
    for i in rng.choice(len(L["idx"]), min(a.n, len(L["idx"])), replace=False):
        frames.append(tile(i, f"{modes[L['mode'][i]]}  ·  {vis(i)}"))

tmp = tempfile.mkdtemp()
for k, F in enumerate(frames):
    w, h = F.size
    F.crop((0, 0, w - w % 2, h - h % 2)).save(os.path.join(tmp, f"{k:05d}.png"))
subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(tmp, "%05d.png"),
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", "30", a.out], check=True)
shutil.rmtree(tmp)
print(f"wrote {a.out}: {len(frames)} {'pairs' if a.pairs else 'images'}, {len(frames) / a.fps:.0f} s")