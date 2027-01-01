"""
Re-make the object tokens of a dataset with the packaged, TASK-FREE ce.Perception -- from the detections already
stored in the token files (render_encode_2cam.py keeps uv / conf per camera), so nothing is rendered again.

Replaced: xyz, nviews, reproj (nan), and for the arm-colour pairs xyz_pair / nviews_pair (each pair frame starts from
the main sequence's perception state at that frame, as before). Kept as they are: uv, conf, yaw / yaw_ok (yaw fusion
has no task rule), cameras, truth, everything else. Train with --tok_dir <out name>.

usage:
  python scripts/retoken.py --dataset fr3_pick_gen/datasets/expert_drawer_v1                    # -> tokens_tf
  python scripts/retoken.py --dataset fr3_pick_gen/datasets/expert_pp_se --single hold --out tokens_tf_hold
  for d in fr3_pick_gen/datasets/expert_drawer_*; do python scripts/retoken.py --dataset $d; done
"""
import argparse
import copy
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ce  # noqa: E402,F401
from ce.perception import Perception  # noqa: E402
from ce.datatypes import Camera, Detections  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--src", default="tokens2")
    ap.add_argument("--out", default="tokens_tf")
    ap.add_argument("--single", default="ray", choices=["ray", "hold"])
    ap.add_argument("--min_conf", type=float, default=0.3)
    ap.add_argument("--filt", default="none", choices=["none", "kf", "kf2"], help="kf / kf2: per-object Kalman filter (ce/conf_calib.json)")
    ap.add_argument("--attach", action="store_true",
                    help="with --filt kf/kf2: grasped objects move with the TCP (gripper_closed + FK of the recorded "
                         "joints from the episode parquet); frames where an object was moved that way are stored with "
                         "its position and 0 views, flagged in 'attached'")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="write nothing; only report (e.g. how often --attach detached)")
    a = ap.parse_args()
    src, dst = os.path.join(a.dataset, a.src), os.path.join(a.dataset, a.out)
    files = sorted(glob.glob(os.path.join(src, "ep_*.npz")))
    if not files:
        raise SystemExit(f"no ep_*.npz in {src}")
    os.makedirs(dst, exist_ok=True)
    fk_tcp = None
    if a.attach:
        import pandas as pd
        import torch
        from fk_encoder.fk_encoder import FKEncoder
        fk = FKEncoder("fr3", os.path.join(ce.ROOT, "configs", "robots.yaml"), project_root=ce.ROOT, device="cpu")

        def fk_tcp(q):
            with torch.no_grad():
                return fk.forward(torch.tensor(q, dtype=torch.float32))[:, :3].numpy().astype(float)
    t0, n, errs, n_det = time.time(), 0, [], 0
    for f in files:
        out = os.path.join(dst, os.path.basename(f))
        if os.path.exists(out) and not a.overwrite and not a.dry_run:
            continue
        z = dict(np.load(f, allow_pickle=True))
        names = [str(x) for x in z["objs"]] if "objs" in z else ["cube", "tape"]
        uv, conf = z["uv"].astype(float), z["conf"].astype(float)
        V = uv.shape[1]
        cams = [Camera(z["cam_K"][k], z["cam_pos"][k], z["cam_xmat"][k]) for k in range(V)]
        P = Perception(names, V, a.min_conf, single=a.single, filt=a.filt, attach=a.attach)
        F = len(uv)
        closed_ep = tcp_ep = None
        if a.attach:
            e = int(os.path.basename(f)[3:9])
            df = pd.read_parquet(os.path.join(a.dataset, "data", "chunk-000", f"episode_{e:06d}.parquet"))
            if len(df) != F:
                raise SystemExit(f"{f}: {F} frames but {len(df)} parquet rows")
            closed_ep = df["gripper_closed"].values > 0.5
            tcp_ep = fk_tcp(np.stack(df["observation.state"].values)[:, :7])
        att = np.zeros((F, len(names)), bool)
        xyz = np.full((F, len(names), 3), np.nan, np.float32); nv = np.zeros((F, len(names)), np.int8)
        pf = np.asarray(z.get("pair_frames", np.zeros(0)), int)
        pair_at = {int(i): k for k, i in enumerate(pf)}
        has_pairs = len(pf) and "uv_pair" in z and len(z["uv_pair"])
        xyzp = np.full((len(pf), len(names), 3), np.nan, np.float32); nvp = np.zeros((len(pf), len(names)), np.int8)
        P.reset()
        for i in range(F):
            if has_pairs and i in pair_at:                   # same perception state as the main frame i
                Q = copy.deepcopy(P)
                op = Q(Detections(z["uv_pair"][pair_at[i]].astype(float), z["conf_pair"][pair_at[i]].astype(float)), cams,
                       closed=bool(closed_ep[i]) if a.attach else False, tcp=tcp_ep[i] if a.attach else None)
                fresh = np.array([m in ("triangulated", "prior") for m in op.mode])
                xyzp[pair_at[i]][fresh] = op.xyz[fresh]
                nvp[pair_at[i]] = np.where(fresh, np.round(op.vis * V), 0)
            o = P(Detections(uv[i], conf[i]), cams, closed=bool(closed_ep[i]) if a.attach else False,
                  tcp=tcp_ep[i] if a.attach else None)
            fresh = np.array([m in ("triangulated", "prior") for m in o.mode])
            xyz[i][fresh] = o.xyz[fresh]                     # unseen: nan / 0 views (the dataset holds the last one)
            att[i] = np.array([m == "attached" for m in o.mode])
            xyz[i][att[i]] = o.xyz[att[i]]                   # moved with the hand: position, 0 views
            nv[i] = np.where(fresh, np.round(o.vis * V), 0)
        n_det += getattr(P, "n_detach", 0)
        if a.dry_run:
            n += 1
            continue
        if a.attach:
            z.update(attached=att)
        z.update(xyz=xyz, nviews=nv, reproj=np.full(nv.shape, np.nan, np.float32), perception=f"ce.taskfree.{a.single}" + ("." + a.filt if a.filt != "none" else "")
                 + (".attach" if a.attach else ""))
        if has_pairs:
            z.update(xyz_pair=xyzp, nviews_pair=nvp)
        np.savez(out, **z)
        if "cube_pos" in z and "cube" in names:
            k = names.index("cube"); ok = nv[:, k] > 0
            if ok.any():
                errs.append(np.median(np.linalg.norm(xyz[ok, k] - z["cube_pos"][ok], axis=1)) * 1000)
        n += 1
    print(f"{dst}: {n} episodes re-tokenised ({a.single}){' [dry run]' if a.dry_run else ''} in {time.time() - t0:.0f} s"
          + (f", detached {n_det}x" if a.attach else "")
          + (f", cube error median of medians {np.median(errs):.1f} mm" if errs else ""))


if __name__ == "__main__":
    main()
