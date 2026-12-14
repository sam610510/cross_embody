#!/usr/bin/env python3
"""
Why does the teacher tilt / fail? For grasp-height intents (gripper straight down), solve plain IK at tilt 0 and
report which check fails: position, orientation, table (per arm segment), camera lines (per arm segment).

  python scripts/diag_teacher.py --arm ur5e_menagerie
"""
import argparse, math, os, sys
import numpy as np
import torch

R = os.path.expanduser("~/cross_embody")
for p in (R, os.path.join(R, "scripts"), os.path.join(R, "fr3_pick_gen", "scripts"), os.path.join(R, "vision")):
    sys.path.insert(0, p)
ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--n", type=int, default=1024)
ap.add_argument("--z", type=float, default=0.03, help="TCP height of the intents [m]")
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"

import yaml, mujoco
import train_stage2_align as TA
from fk_encoder.fk_encoder import FKEncoder
from decision_core.model import load_frozen_stage1, tcp_ik
from decision_core.arm_teacher import ArmTeacher
from render_encode_2cam import CAM_A, CAM_B
import build_scene
from generate_fr3_expert_data import resolve_joint_and_actuator_ids

cfg = yaml.safe_load(open(TA.ROBOTS_YAML))[a.arm]
enc = FKEncoder(a.arm, TA.ROBOTS_YAML, project_root=R, device=DEV); TA.setup_target(a.arm, enc)
dof = int(cfg["arm_dof"]); lim = np.asarray(TA.TGT_JOINT_LIMITS, np.float64).reshape(dof, 2)
w = getattr(TA, "TGT_WRAP", None); wrap = np.zeros(dof, bool) if w is None else np.asarray(w, bool).reshape(-1)[:dof]
fk, _, _, _ = load_frozen_stage1(device=DEV)
mf = build_scene.build_model(); df = mujoco.MjData(mf); fj = resolve_joint_and_actuator_ids(mf)[0]
qf = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785]); df.qpos[[mf.jnt_qposadr[j] for j in fj]] = qf
mujoco.mj_kinematics(mf, df)
Rh = df.xmat[mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_BODY, "hand_hand")].reshape(3, 3)
r6 = fk.forward(torch.tensor(qf[None], dtype=torch.float32, device=DEV))[0, 3:9].detach().cpu().numpy()
cols = abs(np.linalg.norm(r6[:3]) - 1) + abs(r6[:3] @ r6[3:6]) < abs(np.linalg.norm(r6[0::2]) - 1) + abs(r6[0::2] @ r6[1::2])
x_, y_ = (r6[:3], r6[3:6]) if cols else (r6[0::2], r6[1::2])
C = Rh.T @ np.stack([x_, y_, np.cross(x_, y_)], 1)
T = ArmTeacher(enc, lim, wrap, C, cols, [CAM_A, CAM_B], ik_fn=lambda e, q, p, r, n: tcp_ik(e, q, p, r, iters=n),
               ik_seed=cfg.get("ik_seed"), device=DEV)
print(f"[diag] {a.arm}: key_links {cfg.get('key_links')}  ik_seed {cfg.get('ik_seed')}")

g = torch.Generator().manual_seed(0)
U = lambda lo, hi: lo + (hi - lo) * torch.rand(a.n, generator=g)
P = torch.stack([U(0.25, 0.72), U(-0.38, 0.42), torch.full((a.n,), a.z)], 1).to(DEV)
R6 = T.intent_down(U(-math.pi / 4, math.pi / 4).to(DEV))
q = T.seed_for(P)
with torch.no_grad():
    for _ in range(60):
        q = torch.max(torch.min(tcp_ik(enc, q, P, R6, iters=1), T.hi), T.lo)
    f = enc.forward(q)
    ep = (f[:, :3] - P).norm(dim=1) * 1000; er = (f[:, 3:9] - R6).norm(dim=1)
    pos, _ = enc._key_frames(q)
    print("key-point heights at grasp height (median over intents) [m]: "
          + "  ".join(f"{k} {pos[k][:, 2].median():.3f}" for k in pos))
    Pts = T.arm_points(q)                                    # (B, 18, 3): 6 per segment
    tab = torch.relu(T.clear - (Pts[..., 2] - T.r_link - T.table_z))
    _, _, tab_all, cam_all = T.penalties(q, P)
ok_p, ok_r = ep < 2, er < 0.03
print(f"\nplain IK at tilt 0, TCP z = {a.z} m, {a.n} intents:")
print(f"  position < 2 mm   {ok_p.float().mean():.0%}     orientation < 0.03   {ok_r.float().mean():.0%}")
print(f"  table   > 5 mm violation: {(tab_all > 0.005).float().mean():.0%}  of intents")
for k, nm in enumerate(("shoulder->elbow", "elbow->wrist", "wrist->70% TCP")):
    s = tab[:, 6 * k:6 * k + 6]
    print(f"     {nm:16s} {(s.amax(1) > 0.005).float().mean():5.0%}   worst point index "
          f"{s.argmax(1)[s.amax(1) > 0.005].mode().values.item() if (s.amax(1) > 0.005).any() else '-'}  "
          f"median violation {s.amax(1)[s.amax(1) > 0.005].median().item() * 1000 if (s.amax(1) > 0.005).any() else 0:.0f} mm")
print(f"  camera  > 5 mm violation: {(cam_all > 0.005).float().mean():.0%}  of intents")
good = ok_p & ok_r & (tab_all < 0.005) & (cam_all < 0.005)
print(f"  all checks pass (would be 'upright'): {good.float().mean():.0%}")