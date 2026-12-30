"""
Calibrate the perception measurement model from TRAINING data only (no evaluation results):
  1. per-view keypoint pixel error |uv - true_uv| as a function of the encoder confidence c -> sigma_px(c)
  2. object speed per step (from the true cube positions) -> process noise of the per-object filter

Reads the token files (render_encode_2cam.py stores uv, conf, true_uv, cube_pos per frame), nothing is rendered.

  python scripts/calib_conf.py --datasets fr3_pick_gen/datasets/expert_pp_se fr3_pick_gen/datasets/expert_drawer_v1
  -> prints the tables, writes ce/conf_calib.json
"""
import argparse
import glob
import json
import os

import numpy as np

EDGES = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.01]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--src", default="tokens2")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "ce", "conf_calib.json"))
    a = ap.parse_args()
    C, E, O, V = [], [], [], []          # conf, pixel error, object name, speed
    nf = 0
    for ds in a.datasets:
        for f in sorted(glob.glob(os.path.join(ds, a.src, "ep_*.npz"))):
            z = np.load(f, allow_pickle=True)
            if "true_uv" not in z:
                continue
            names = [str(x) for x in z["objs"]] if "objs" in z else ["cube", "tape"]
            uv, conf, tu = z["uv"].astype(float), z["conf"].astype(float), z["true_uv"].astype(float)
            W, H = float(z["width"]), float(z["height"])
            inside = (tu[..., 0] >= 0) & (tu[..., 0] < W) & (tu[..., 1] >= 0) & (tu[..., 1] < H)
            e = np.linalg.norm(uv - tu, axis=-1)
            m = np.isfinite(e) & inside
            for k, n in enumerate(names):
                mk = m[:, :, k]
                C.append(conf[:, :, k][mk]); E.append(e[:, :, k][mk]); O.append(np.full(mk.sum(), n))
            for key in ("cube_pos", "handle_pos"):              # every object that moves in the training data
                if key in z and np.asarray(z[key]).ndim == 2 and len(z[key]) > 1:
                    v_ = np.linalg.norm(np.diff(z[key].astype(float), axis=0), axis=1)
                    V.append(v_[np.isfinite(v_)])
            nf += 1
    if not nf:
        raise SystemExit("no token files with true_uv")
    C, E, O = np.concatenate(C), np.concatenate(E), np.concatenate(O)
    out = {"edges": EDGES, "files": nf, "sigma_px": {}, "median_px": {}, "p90_px": {}, "n": {}}
    print(f"{nf} episodes | per-view keypoint error vs encoder confidence (pixels)")
    for n in ["all"] + sorted(set(O)):
        sel = np.ones(len(C), bool) if n == "all" else O == n
        rows = []
        print(f"  {n}")
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            mk = sel & (C >= lo) & (C < hi)
            if mk.sum() < 50:
                rows.append(None); continue
            e = E[mk]
            # robust scale that keeps the heavy tail: RMS of the errors after dropping the top 1 % (gross outliers
            # beyond any Gaussian are handled by the gate, not by the variance)
            s = float(np.sqrt(np.mean(np.minimum(e, np.percentile(e, 99)) ** 2)))
            rows.append(s)
            print(f"    conf {lo:.2f}-{hi:.2f}: {mk.sum():8d} views | median {np.median(e):6.1f}  p90 {np.percentile(e, 90):6.1f}"
                  f"  p99 {np.percentile(e, 99):6.1f} px | >10 px {np.mean(e > 10):5.1%} | sigma {s:6.1f}")
        out["sigma_px"][n] = rows
    if V:
        v = np.concatenate(V) * 1000
        out["speed_mm_per_step"] = {q: float(np.percentile(v, q)) for q in (50, 90, 99, 99.9)}
        out["speed_mm_per_step"]["max"] = float(v.max())
        print(f"  object speed per step (cube + drawer handle (true positions): median {np.median(v):.2f}  p90 {np.percentile(v, 90):.2f}  "
              f"p99 {np.percentile(v, 99):.2f}  p99.9 {np.percentile(v, 99.9):.2f}  max {v.max():.2f} mm")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
