"""
Posture-head diagnostic for a task-space vision core (--posture_head), on the VALIDATION episodes of a dataset.

The posture head predicts, per chunk step, the FR3 elbow and wrist key vectors (fk features 9:15) and one
log-variance per key vector (Gaussian NLL). If it learned WHEN the posture matters, the predicted sigma should be
small where the demonstrations agree on the posture (reaching into the drawer, pulling the handle) and large where
they do not (free-space transport).

Per expert phase (phase_name column):
  n             samples
  err e / w     |predicted - true| key vector, elbow / wrist, chunk step 0 and K-1      [key-vector units x 1000]
  sigma e / w   predicted std per coordinate (median)                                     [same units]
  spread e / w  std of the TRUE key vectors over the phase's samples (how much postures vary in the demos)
  z             mean (err^2 / 3 sigma^2): ~1 = calibrated, >1 over-confident, <1 under-confident
and the correlation between predicted sigma and the actual error over all samples.

  cd ~/cross_embody
  python decision_core/diag_posture.py --ckpt checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42_drw6.pt
"""
import argparse, os, sys

import numpy as np
import torch

R = os.path.expanduser("~/cross_embody")
for p_ in (R, os.path.join(R, "fr3_pick_gen", "scripts")):
    sys.path.insert(0, p_)
import decision_core_dataset as dcd                                                   # noqa: E402
from decision_core.model import load_frozen_stage1                                    # noqa: E402
from decision_core.vision_core import load_vision_core, tcp_tokens, REL_M             # noqa: E402
from decision_core.vision_dataset import build_vision_datasets                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--dataset", default="expert_drawer_v1")
ap.add_argument("--tok_dir", default="tokens2")
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--max_samples", type=int, default=0, help="0 = all validation samples")
args = ap.parse_args()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    fk, _, _, _ = load_frozen_stage1(device=DEV)
    core, c = load_vision_core(args.ckpt if os.path.isabs(args.ckpt) else os.path.join(R, args.ckpt), DEV)
    core.eval()
    if not core.posture_head:
        raise SystemExit("this checkpoint has no posture head")
    K, T = int(c["chunk"]), int(c["t_history"])
    dcd.CHUNK = K
    dcd.NS_PROB = 0.0
    kw = dict(coord=c.get("coord", "xyz"), tok_dir=args.tok_dir, n_freq=c["n_freq"], use_z=False)
    if c.get("objs"):
        kw.update(objs=c["objs"], n_extra=c.get("n_extra", 0), r_sel=c.get("anc_rsel", 0.07))
    _, va = build_vision_datasets(args.dataset, T, **kw)
    idx = np.arange(len(va))
    if args.max_samples and len(idx) > args.max_samples:
        idx = np.random.default_rng(0).choice(idx, args.max_samples, replace=False)
    phase = np.array([str(va.episode_dfs[e]["phase_name"].iloc[t]) if "phase_name" in va.episode_dfs[e].columns
                      else "?" for e, t in (va.samples[i] for i in idx)])
    use_tcp = bool(c.get("use_tcp", False))
    E, S, L = [], [], []                          # errors (N, K, 2), sigma (N, K, 2), true key vectors (N, 6)
    with torch.no_grad():
        for s in range(0, len(idx), args.batch):
            items = [va[int(i)] for i in idx[s:s + args.batch]]
            b = {k: torch.stack([it[k] for it in items]).to(DEV) for k in
                 ("q_hist", "finger_hist", "cube_hist", "tape_goal", "q_chunk", "cam_pos", "cam_xmat", "cam_K")}
            B = b["q_hist"].shape[0]
            z_hist = fk.forward(b["q_hist"].reshape(-1, 7))[:, :9].view(B, -1, 9)
            tcp = tcp_tokens(fk, b["q_hist"], b["cam_pos"], b["cam_xmat"], b["cam_K"], c["n_freq"], None,
                             coord=kw["coord"]) if use_tcp else None
            core(z_hist, b["finger_hist"], b["cube_hist"], b["tape_goal"], tcp)
            kv, lv = core.last_post                                                 # (B,K,6), (B,K,2)
            f_true = fk.forward(b["q_chunk"].reshape(-1, 7))[:, 9:15].view(B, K, 6)
            err = (kv - f_true).view(B, K, 2, 3).norm(dim=-1)                       # (B, K, 2)
            sig = torch.exp(0.5 * lv.clamp(-8, 8)) * REL_M                          # per-coordinate std
            E.append(err.cpu().numpy()); S.append(sig.cpu().numpy()); L.append(f_true[:, 0].cpu().numpy())
    E, S, L = np.concatenate(E), np.concatenate(S), np.concatenate(L)
    z = (E ** 2 / (3 * S ** 2))
    order = list(dict.fromkeys(str(va.episode_dfs[0]["phase_name"].iloc[i]) for i in range(len(va.episode_dfs[0]))))
    order += [p for p in np.unique(phase) if p not in order]
    print(f"\n[posture head] {args.ckpt} | {args.dataset} validation, {len(idx)} samples, K={K} | units: key vector x 1000 "
          f"(mm if the key vectors are in metres)")
    print(f"{'phase':12s} {'n':>6s} | {'err e/w k0':>13s} {'err e/w kK':>13s} | {'sigma e/w':>13s} | {'spread e/w':>13s} | {'z':>5s}")
    for ph in order:
        m = phase == ph
        if m.sum() < 20:
            continue
        sp = [np.linalg.norm(L[m][:, 3 * j:3 * j + 3] - L[m][:, 3 * j:3 * j + 3].mean(0), axis=1).mean() for j in (0, 1)]
        print(f"{ph:12s} {m.sum():6d} | {1e3 * np.median(E[m, 0, 0]):5.1f} {1e3 * np.median(E[m, 0, 1]):5.1f}   "
              f"{1e3 * np.median(E[m, -1, 0]):5.1f} {1e3 * np.median(E[m, -1, 1]):5.1f}   | "
              f"{1e3 * np.median(S[m, :, 0]):5.1f} {1e3 * np.median(S[m, :, 1]):5.1f}   | "
              f"{1e3 * sp[0]:5.1f} {1e3 * sp[1]:5.1f}   | {np.mean(z[m]):5.2f}")
    r = [np.corrcoef(np.log(S[:, :, j].ravel()), np.log(E[:, :, j].ravel() + 1e-6))[0, 1] for j in (0, 1)]
    print(f"{'all':12s} {len(idx):6d} | {1e3 * np.median(E[:, 0, 0]):5.1f} {1e3 * np.median(E[:, 0, 1]):5.1f}   "
          f"{1e3 * np.median(E[:, -1, 0]):5.1f} {1e3 * np.median(E[:, -1, 1]):5.1f}   | "
          f"{1e3 * np.median(S[:, :, 0]):5.1f} {1e3 * np.median(S[:, :, 1]):5.1f}   |               | {np.mean(z):5.2f}")
    print(f"correlation log sigma vs log error: elbow {r[0]:+.2f}, wrist {r[1]:+.2f}  "
          f"(> 0: the head knows where it is unsure)")
    lo, hi = np.percentile(S[:, :, 0], 25), np.percentile(S[:, :, 0], 75)
    print(f"elbow sigma: lowest quarter < {1e3 * lo:.1f}, highest quarter > {1e3 * hi:.1f}; phases with the smallest "
          f"sigma should be the ones where the posture is constrained (handle, in the drawer)")


if __name__ == "__main__":
    main()