"""Synthetic test of ce.Perception (numpy only): two cameras, 1 px noise, occlusions. Run: python tests/test_perception_synth.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ce  # noqa: E402,F401
from ce.perception import Perception  # noqa: E402
from ce.datatypes import Camera, Detections  # noqa: E402
from vision.triangulate import project  # noqa: E402


def look_at(pos, target):
    z = np.asarray(pos, float) - target; z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.column_stack([x, y, z])


def main():
    W, H, fovy = 960, 540, 42.0
    f = 0.5 * H / np.tan(np.radians(fovy) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    C = np.array([0.475, 0.025, 0.0])
    cams = [Camera(K, np.array(p, float), look_at(p, C)) for p in ([0.85, 0.65, 0.50], [0.85, -0.65, 0.50])]
    rng = np.random.default_rng(0)
    F = 300
    # object 0 moves (picked up and carried), object 1 is static
    t = np.linspace(0, 1, F)[:, None]
    p0 = np.array([0.40, 0.15, 0.025]) * (1 - t) + np.array([0.55, -0.20, 0.12]) * t
    p1 = np.repeat(np.array([[0.50, -0.10, 0.0]]), F, 0)
    P = np.stack([p0, p1], 1)
    uv = np.zeros((F, 2, 2, 2)); conf = np.ones((F, 2, 2))
    for i in range(F):
        for v in range(2):
            for k in range(2):
                uv[i, v, k] = project(P[i, k], *cams[v].tuple())[0] + rng.normal(0, 1.0, 2)
    conf[100:150, 1, 0] = 0.0          # object 0: camera B occluded  -> ray closest to own last estimate
    conf[150:180, :, 0] = 0.0          # object 0: both occluded       -> held, vis 0
    per = Perception(["a", "b"], 2)
    xyz, vis, _, modes = per.run_episode(uv, conf, cams)
    err = np.linalg.norm(xyz - P, axis=-1) * 1000
    seg = {"two views": slice(0, 100), "one view": slice(100, 150), "hidden (held)": slice(150, 180),
           "seen again": slice(181, 300)}
    for n, s in seg.items():
        print(f"  object a, {n:14s}: error median {np.median(err[s, 0]):6.1f} mm, vis {vis[s, 0].mean():.2f}, "
              f"mode {modes[s.start][0]}")
    print(f"  object b (static, two views): median {np.median(err[:, 1]):.2f} mm")
    assert np.median(err[0:100, 0]) < 3.0 and np.median(err[:, 1]) < 3.0
    assert (vis[150:180, 0] == 0).all() and modes[160][0] == "held"
    assert np.median(err[181:, 0]) < 3.0
    print("OK")


if __name__ == "__main__":
    main()
