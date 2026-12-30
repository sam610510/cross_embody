"""
Offline comparison of the task-free estimators on recorded detections (token files, nothing rendered):
  filt none (current) vs filt kf (per-object Kalman filter, ce/conf_calib.json)
Error of every frame's estimate vs the true position (cube_pos per frame, place_pos for the tape, handle_pos).

  python scripts/check_filter.py --datasets fr3_pick_gen/datasets/expert_pp_dag4 fr3_pick_gen/datasets/expert_drawer_dag5
"""
import argparse
import glob
import os
import sys

import numpy as np

FILTS = ("none", "kf", "kf2")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ce  # noqa: E402,F401
from ce.datatypes import Camera, Detections  # noqa: E402
from ce.perception import Perception  # noqa: E402


def truth(z, names, F):
    T = {}
    if "cube_pos" in z and "cube" in names:
        T["cube"] = z["cube_pos"].astype(float)
    if "place_pos" in z and "tape" in names and np.asarray(z["place_pos"]).size == 3:
        T["tape"] = np.repeat(np.asarray(z["place_pos"], float)[None], F, 0)
    if "handle_pos" in z and "handle" in names and np.asarray(z["handle_pos"]).ndim == 2:
        T["handle"] = z["handle_pos"].astype(float)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--src", default="tokens2")
    ap.add_argument("--max_eps", type=int, default=200, help="per dataset")
    a = ap.parse_args()
    E = {}                                   # (filt, obj) -> list of errors [mm]
    for ds in a.datasets:
        for f in sorted(glob.glob(os.path.join(ds, a.src, "ep_*.npz")))[:a.max_eps]:
            z = np.load(f, allow_pickle=True)
            names = [str(x) for x in z["objs"]] if "objs" in z else ["cube", "tape"]
            uv, conf = z["uv"].astype(float), z["conf"].astype(float)
            V, F = uv.shape[1], len(uv)
            cams = [Camera(z["cam_K"][k], z["cam_pos"][k], z["cam_xmat"][k]) for k in range(V)]
            T = truth(z, names, F)
            for filt in FILTS:
                P = Perception(names, V, 0.3, filt=filt)
                for i in range(F):
                    o = P(Detections(uv[i], conf[i]), cams)
                    for n, tr in T.items():
                        k = names.index(n)
                        if np.all(np.isfinite(o.xyz[k])) and np.all(np.isfinite(tr[i])):
                            E.setdefault((filt, n), []).append(np.linalg.norm(o.xyz[k] - tr[i]) * 1000)
    print("estimate vs true position, every frame [mm]")
    for n in sorted({k[1] for k in E}):
        for filt in FILTS:
            e = np.array(E.get((filt, n), []))
            if len(e):
                print(f"  {n:7s} {filt:4s} frames {len(e):7d} | median {np.median(e):5.1f}  p90 {np.percentile(e, 90):6.1f}  "
                      f"p99 {np.percentile(e, 99):6.1f}  max {e.max():6.1f} | >20 mm {np.mean(e > 20):6.2%}  >50 mm {np.mean(e > 50):6.2%}")


if __name__ == "__main__":
    main()
