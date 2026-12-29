"""
Perception check on RECORDED detections (no rendering, no GPU): the token files written by
vision/render_encode_2cam.py keep the encoder output (uv, conf, yaw_cam), the cameras and the true positions.

  1. legacy   ce.Perception + ce.LegacyPrior must reproduce the stored xyz (old tri()) -> packaging is correct
  2. taskfree ce.Perception without any prior: error to the simulator truth, next to the legacy error
             -> what the task-specific priors were worth (and where: gripper open / closed)

usage (server):
  python tests/check_perception.py --tokens fr3_pick_gen/datasets/expert_drawer_v1/tokens2 --max_eps 50
  python tests/check_perception.py --tokens fr3_pick_gen/datasets/expert_pp_se/tokens2 --no_drawer --max_eps 50
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ce  # noqa: E402,F401  (paths)
from ce.legacy_prior import LegacyPrior  # noqa: E402
from ce.perception import Perception  # noqa: E402
from ce.datatypes import Camera  # noqa: E402


VARIANTS = {
    "ray": dict(single="ray"),
    "ray_strict": dict(single="ray", single_gate=0.01, single_min_conf=0.6),
    "hold": dict(single="hold"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True, help="directory with ep_XXXXXX.npz from render_encode_2cam.py")
    ap.add_argument("--episodes", default=None, help="parquet episode dir (gripper_closed, TCP); default: ../data/chunk-000")
    ap.add_argument("--max_eps", type=int, default=50)
    ap.add_argument("--min_conf", type=float, default=0.3)
    ap.add_argument("--no_drawer", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(ce.ROOT, "fr3_pick_gen", "scripts"))
    import build_scene as BS
    import torch
    from fk_encoder.fk_encoder import FKEncoder
    fk = FKEncoder("fr3", os.path.join(ce.ROOT, "configs", "robots.yaml"), project_root=ce.ROOT, device="cpu")

    def fk_tcp(q):
        with torch.no_grad():
            return fk.forward(torch.tensor(q, dtype=torch.float32))[:, :3].numpy().astype(float)
    files = sorted(glob.glob(os.path.join(a.tokens, "ep_*.npz")))[:a.max_eps]
    ep_dir = a.episodes or os.path.join(os.path.dirname(os.path.abspath(a.tokens.rstrip("/"))), "data", "chunk-000")
    if not files:
        raise SystemExit(f"no ep_*.npz in {a.tokens}")
    rows, mism = [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        e = int(os.path.basename(f)[3:9])
        names = [str(n) for n in z["objs"]] if "objs" in z else ["cube", "tape"]   # older token files
        uv = z["uv"].astype(float); conf = z["conf"].astype(float)
        yaw = None
        if "yaw_cam" in z and "cube" in names:                     # stored for the cube only: (F, V, 2)
            yaw = np.zeros(uv.shape[:3] + (2,))
            yaw[:, :, names.index("cube")] = z["yaw_cam"].astype(float)
        cams = [Camera(z["cam_K"][k], z["cam_pos"][k], z["cam_xmat"][k]) for k in range(len(z["cam_K"]))]
        df = pd.read_parquet(os.path.join(ep_dir, f"episode_{e:06d}.parquet"))
        closed = df["gripper_closed"].values > 0.5 if "gripper_closed" in df else np.zeros(len(uv), bool)
        tcp = fk_tcp(np.stack(df["observation.state"].values)[:, :7])   # legacy in-hand test needs the TCP
        # truth
        true = {"cube": z["cube_pos"], "tape": np.repeat(np.asarray(z["place_pos"])[None], len(uv), 0)}
        if "handle" in names and "handle_pos" in z:
            true["handle"] = z["handle_pos"]
        # 1. legacy
        drawer = None if a.no_drawer else BS.DRAWER
        handle_z = float(z["handle_pos"][0, 2]) if (drawer is not None and "handle_pos" in z) else None
        lp = LegacyPrior(names, BS.TABLE_TOP_Z, BS.OBJECT_HALF_SIZE, drawer, handle_z)
        # the old tri() yaw slot is only used for the yaw extras; positions are what we compare
        P_old = Perception(names, len(cams), a.min_conf, prior=lp)
        x_old, v_old, _, _ = P_old.run_episode(uv, conf, cams, None, closed, tcp)
        ok = (z["nviews"] > 0)
        d = np.abs(np.where(ok[..., None], x_old - z["xyz"], 0.0)).max()
        mism.append(d)
        # 2. task-free variants (single-view handling)
        for var, kw in VARIANTS.items():
            P_new = Perception(names, len(cams), a.min_conf, yaw_slot="cube" if yaw is not None else None, **kw)
            x_new, v_new, ex_new, modes = P_new.run_episode(uv, conf, cams, yaw, closed)
            for k, n in enumerate(names):
                if n not in true:
                    continue
                t = true[n]
                for i in range(len(uv)):
                    rows.append(dict(var=var, ep=e, obj=n, closed=bool(closed[i]),
                                     err_old=np.linalg.norm(x_old[i, k] - t[i]) * 1000,
                                     err_new=np.linalg.norm(x_new[i, k] - t[i]) * 1000,
                                     mode=modes[i][k], vis_new=v_new[i, k]))
    print(f"[1] legacy reproduction: max |xyz - stored| over seen frames = {max(mism) * 1000:.4f} mm "
          f"({'OK' if max(mism) < 1e-5 else 'MISMATCH'}, float16 storage ~1e-3 mm) over {len(files)} episodes")
    r = pd.DataFrame(rows).replace([np.inf], np.nan)
    print("[2] error to the simulator truth [mm], median / p95 (frames with an estimate)")
    for (o, c), g in r.groupby(["obj", "closed"]):
        g0 = g[g["var"] == list(VARIANTS)[0]]
        line = f"    {o:7s} {'closed' if c else 'open  '}  legacy {g0.err_old.median():5.1f} / {g0.err_old.quantile(.95):6.1f}"
        for var in VARIANTS:
            gv = g[g["var"] == var]
            line += f" | {var} {gv.err_new.median():5.1f} / {gv.err_new.quantile(.95):6.1f}"
        print(line)
    print("[3] task-free modes per variant (share of frames)")
    for (var, o), g in r.groupby(["var", "obj"]):
        print(f"    {var:10s} {o:7s} " + ", ".join(f"{m} {100 * (g['mode'] == m).mean():.0f}%"
                                                for m in ("triangulated", "prior", "rejected", "held", "none")))

if __name__ == "__main__":
    main()
