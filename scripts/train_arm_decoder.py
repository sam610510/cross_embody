#!/usr/bin/env python3
"""
Stage 2b: a new arm's own DECODER, distilled from the arm-agnostic teacher (decision_core/arm_teacher.py).
Separate from the rest of the pipeline: nothing else reads its output unless eval_pp_vision.py is given
--arm_decoder <checkpoint>.

  1. sample intents over the task region: TCP position (table area, grasp height .. carry height), gripper straight
     down with any yaw (the FR3 convention of the decision layer)
  2. the teacher solves each for THIS arm: joint angles within its limits, smallest tilt about the finger axis,
     arm clear of the table, not hiding the target from the two cameras
  3. reachability report (where this arm needs a tilt / cannot do it at all)
  4. the student (ArmDecoder) learns intent -> (joints, tilt); validated before and after a few IK steps
     (the hybrid used at run time: student = which posture / tilt, IK = exact position)

  python scripts/train_arm_decoder.py --arm kuka_iiwa14 --tag _clean
"""
import argparse, math, os, sys, time

import numpy as np
import torch

R = os.path.expanduser("~/cross_embody")
for p in (R, os.path.join(R, "scripts"), os.path.join(R, "fr3_pick_gen", "scripts"), os.path.join(R, "vision")):
    sys.path.insert(0, p)
ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--tag", default="_clean")
ap.add_argument("--n", type=int, default=20000, help="intents for the teacher")
ap.add_argument("--batch_teacher", type=int, default=1024)
ap.add_argument("--teacher_iters", type=int, default=200)
ap.add_argument("--teacher_seeds", type=int, default=3)
ap.add_argument("--tilt_max", type=float, default=30.0)
ap.add_argument("--x", type=float, nargs=2, default=[0.25, 0.72])
ap.add_argument("--y", type=float, nargs=2, default=[-0.38, 0.42])
ap.add_argument("--z", type=float, nargs=2, default=[0.02, 0.30], help="TCP height range [m]")
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--patience", type=int, default=30)
ap.add_argument("--refine", type=int, default=5, help="IK steps after the student (validation = run-time hybrid)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hold_frac", type=float, default=0.5,
                help="fraction of intents with the cube in the hand (placing: the position is where the CUBE lands)")
ap.add_argument("--out", default="", help="checkpoint path (default checkpoints/stage2_decoder_<arm><tag>.pt)")
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

import yaml
import mujoco
import train_stage2_align as TA
from fk_encoder.fk_encoder import FKEncoder
from decision_core.model import load_frozen_stage1, tcp_ik
from decision_core.arm_teacher import ArmTeacher, ArmDecoder
from render_encode_2cam import CAM_A, CAM_B
import build_scene
from generate_fr3_expert_data import resolve_joint_and_actuator_ids

cfg = yaml.safe_load(open(TA.ROBOTS_YAML))[a.arm]
enc = FKEncoder(a.arm, TA.ROBOTS_YAML, project_root=R, device=DEV); TA.setup_target(a.arm, enc)
dof = int(cfg["arm_dof"])
lim = np.asarray(TA.TGT_JOINT_LIMITS, np.float64).reshape(dof, 2)
w = getattr(TA, "TGT_WRAP", None)
wrap = np.zeros(dof, bool) if w is None else np.asarray(w, bool).reshape(-1)[:dof]

# FR3 convention: R_enc = R_phys C (R_phys = Franka hand axes: z approach, y finger axis); r6 layout
fk, _, _, _ = load_frozen_stage1(device=DEV)
mf = build_scene.build_model(); df = mujoco.MjData(mf); fj = resolve_joint_and_actuator_ids(mf)[0]
qf = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785]); df.qpos[[mf.jnt_qposadr[j] for j in fj]] = qf
mujoco.mj_kinematics(mf, df)
Rh = df.xmat[mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_BODY, "hand_hand")].reshape(3, 3)
r6 = fk.forward(torch.tensor(qf[None], dtype=torch.float32, device=DEV))[0, 3:9].detach().cpu().numpy()
cands = [(r6[:3], r6[3:6]), (r6[0::2], r6[1::2])]
cols = abs(np.linalg.norm(r6[:3]) - 1) + abs(r6[:3] @ r6[3:6]) < abs(np.linalg.norm(r6[0::2]) - 1) + abs(r6[0::2] @ r6[1::2])
x_, y_ = (r6[:3], r6[3:6]) if cols else (r6[0::2], r6[1::2])
Re = np.stack([x_, y_, np.cross(x_, y_)], 1)
C = Rh.T @ Re

teacher = ArmTeacher(enc, lim, wrap, C, cols, [CAM_A, CAM_B], ik_fn=lambda e, q, p, r, n: tcp_ik(e, q, p, r, iters=n),
                     ik_seed=cfg.get("ik_seed"), tilt_max_deg=a.tilt_max, device=DEV)
out = a.out or os.path.join(R, "checkpoints", f"stage2_decoder_{a.arm}{a.tag}.pt")
out = out if os.path.isabs(out) else os.path.join(R, out)
os.makedirs(os.path.dirname(out), exist_ok=True)
import hashlib, inspect, decision_core.arm_teacher as _AT
# the cache key covers everything the labels depend on: teacher code, the arm's robots.yaml entry, the sampling
_key = hashlib.md5((inspect.getsource(_AT) + repr(sorted(cfg.items())) + repr((a.n, a.seed, a.x, a.y, a.z, a.tilt_max,
                    a.teacher_iters, a.teacher_seeds))).encode()).hexdigest()[:8]
cache = os.path.join(R, "cache", f"decoder_teacher_{a.arm}{a.tag}_n{a.n}_s{a.seed}_{_key}.pt")
print(f"[decoder] {a.arm}: dof {dof}, continuous {wrap.tolist()}, tilt <= {a.tilt_max} deg, ik_seed {cfg.get('ik_seed')}")

# ------------------------------------------------------------------ 1-2 teacher labels
if os.path.exists(cache):
    D = torch.load(cache, map_location=DEV); print(f"[teacher] cache {cache}")
else:
    g = torch.Generator().manual_seed(a.seed)
    U = lambda lo, hi: lo + (hi - lo) * torch.rand(a.n, generator=g)
    P = torch.stack([U(*a.x), U(*a.y), U(*a.z)], 1).to(DEV)
    yaw = (U(-math.pi / 4, math.pi / 4)).to(DEV)
    R6 = teacher.intent_down(yaw)
    # holding: grasped upright (half) or with a tilt (half, any tilt the arm may have needed at the grasp)
    H = (torch.rand(a.n, generator=g) < a.hold_frac).float().to(DEV)
    Gt = torch.where(torch.rand(a.n, generator=g) < 0.5, torch.zeros(a.n),
                     U(-math.radians(a.tilt_max), math.radians(a.tilt_max))).to(DEV) * H
    Q, Tt, ok, pos, comp = [], [], [], [], []
    t0 = time.time()
    for i in range(0, a.n, a.batch_teacher):
        sl = slice(i, i + a.batch_teacher)
        q, t, info = teacher.solve(P[sl], R6[sl], iters=a.teacher_iters, n_seeds=a.teacher_seeds, hold=H[sl], g=Gt[sl])
        Q.append(q); Tt.append(t); ok.append(info["ok"]); pos.append(info["pos_mm"]); comp.append(info["comp_mm"])
        print(f"[teacher] {min(i + a.batch_teacher, a.n)}/{a.n}  ok {info['ok'].float().mean():.1%}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    D = dict(P=P, R6=R6, H=H, G=Gt, Q=torch.cat(Q), T=torch.cat(Tt), ok=torch.cat(ok), pos=torch.cat(pos),
             comp=torch.cat(comp))
    os.makedirs(os.path.dirname(cache), exist_ok=True); torch.save(D, cache)

# ------------------------------------------------------------------ 3 reachability
r = D["P"][:, :2].norm(dim=1).cpu().numpy(); low = (D["P"][:, 2] < 0.06).cpu().numpy()
hold = D["H"].cpu().numpy() > 0.5; grasp_tilt = np.degrees(D["G"].cpu().numpy())
tilt = np.degrees(D["T"].abs().cpu().numpy()); okn = D["ok"].cpu().numpy()
print(f"\n[reach] {a.arm}: teacher solved {okn.mean():.1%} of the intents (position < 2 mm, clear of table and camera lines)")
print("   radius [m]   n    upright   tilt<=10   tilt>10   unsolved     (TCP below 6 cm = grasp / place height)")
for lo_, hi_ in ((0.25, 0.35), (0.35, 0.40), (0.40, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.9)):
    m = low & (r >= lo_) & (r < hi_) & ~hold
    if m.sum():
        print(f"   {lo_:.2f}-{hi_:.2f}  {m.sum():5d}   {np.mean(okn[m] & (tilt[m] < 0.5)):6.0%}   "
              f"{np.mean(okn[m] & (tilt[m] >= 0.5) & (tilt[m] <= 10)):6.0%}   {np.mean(okn[m] & (tilt[m] > 10)):6.0%}   "
              f"{np.mean(~okn[m]):6.0%}")

print("\n[place] cube in the hand, release height: tilt the arm releases with vs the tilt it was grasped with")
print("   radius [m]   grasped upright: release upright | grasped tilted: release at the SAME tilt | landing comp median")
dt = np.abs(np.degrees(D["T"].cpu().numpy()) - grasp_tilt); cm = D["comp"].cpu().numpy()
for lo_, hi_ in ((0.25, 0.35), (0.35, 0.40), (0.40, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.9)):
    m = low & (r >= lo_) & (r < hi_) & hold & okn
    m0, m1 = m & (np.abs(grasp_tilt) < 0.5), m & (np.abs(grasp_tilt) >= 0.5)
    if m.sum():
        print(f"   {lo_:.2f}-{hi_:.2f}      {np.mean(dt[m0] < 0.5) if m0.any() else float('nan'):6.0%}"
              f"                          {np.mean(dt[m1] < 0.5) if m1.any() else float('nan'):6.0%}"
              f"                            {np.median(cm[m]):5.1f} mm")

# ------------------------------------------------------------------ 4 student
keep = D["ok"]
P, R6, Q, Tt = D["P"][keep], D["R6"][keep], D["Q"][keep], D["T"][keep]
CND = torch.stack([D["H"], D["G"]], 1)[keep]
N = len(P); perm = torch.randperm(N, device=DEV); va, tr = perm[:N // 10], perm[N // 10:]
lo_s = np.where(wrap, -np.pi, lim[:, 0]); hi_s = np.where(wrap, np.pi, lim[:, 1])
net = ArmDecoder(dof, lo_s, hi_s, wrap, a.tilt_max, n_cond=2).to(DEV)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
ang = lambda d: torch.atan2(torch.sin(d), torch.cos(d))


def loss_of(idx):
    q, t = net(P[idx], R6[idx], CND[idx])
    lq = (ang(q - Q[idx]) ** 2).sum(1).mean()
    lt = ((t - Tt[idx]) ** 2).mean()
    tgt_p = P[idx] - CND[idx, :1] * teacher.landing_offset(R6[idx], Tt[idx] - CND[idx, 1])
    lp = ((enc.forward(q)[:, :3] - tgt_p) ** 2).sum(1).mean() / 0.01 ** 2
    return lq + lt + 0.1 * lp


best, since = float("inf"), 0
for ep in range(a.epochs):
    net.train(); trp = tr[torch.randperm(len(tr), device=DEV)]
    for b in range(0, len(trp), 512):
        l = loss_of(trp[b:b + 512]); opt.zero_grad(); l.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        lv = loss_of(va).item()
    sch.step(lv)
    if lv < best - 1e-5:
        best, since = lv, 0
        torch.save({"state_dict": net.state_dict(), "config": dict(arm=a.arm, dof=dof, lo=lo_s.tolist(), hi=hi_s.tolist(),
                    wrap=wrap.tolist(), tilt_max=a.tilt_max, C=C.tolist(), r6_cols=bool(cols), n=int(N), cond=True,
                    hold_frac=a.hold_frac,
                    teacher_ok=float(okn.mean()), seed=a.seed)}, out)
    else:
        since += 1
    if ep % 10 == 0 or since == 0:
        print(f"[student ep {ep:3d}] val {lv:.4f}  best {best:.4f}  since {since}", flush=True)
    if since >= a.patience:
        break

# ------------------------------------------------------------------ validation: student alone and the hybrid
ck = torch.load(out, map_location=DEV); net.load_state_dict(ck["state_dict"]); net.eval()
with torch.no_grad():
    q, t = net(P[va], R6[va], CND[va])
    tp = P[va] - CND[va, :1] * teacher.landing_offset(R6[va], t - CND[va, 1])     # the TCP target of THIS tilt
    e0 = (enc.forward(q)[:, :3] - tp).norm(dim=1) * 1000
    tgt = teacher.tilted(R6[va], t)
    lo_t, hi_t = teacher.lo, teacher.hi
    for _ in range(a.refine):
        q = torch.max(torch.min(tcp_ik(enc, q, tp, tgt, iters=1), hi_t), lo_t)
    e1 = (enc.forward(q)[:, :3] - tp).norm(dim=1) * 1000
    dt = np.degrees((t - Tt[va]).abs().cpu().numpy())
print(f"\n[validation] student alone: TCP error median {e0.median():.1f} mm, p90 {e0.quantile(0.9):.1f} mm | "
      f"+{a.refine} IK steps: median {e1.median():.2f} mm, p90 {e1.quantile(0.9):.2f} mm | tilt vs teacher: median "
      f"{np.median(dt):.1f} deg, p90 {np.percentile(dt, 90):.1f} deg")
print(f"[done] {out}")