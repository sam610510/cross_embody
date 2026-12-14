#!/usr/bin/env python3
"""
Does the cube's symmetry help this arm? The cube looks the same after a 90 deg turn about the vertical axis, so
"gripper down at yaw y" and "gripper down at yaw y + 90 / + 180 / - 90" are the same task outcome (yaw is scored mod 90).
For grasp-height intents the teacher solves each variant; per radius: how often the arm can stay upright, the
tilt it needs, and the same for the BEST variant per intent.

  python scripts/reach_symmetry.py --arm kuka_iiwa14

(original text:) Why does the teacher tilt / fail? For grasp-height intents (gripper straight down), solve plain IK at tilt 0 and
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
ap.add_argument("--rmax", type=float, default=0.50)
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
print(f"[diag v2: seed = home pose turned to the target] {a.arm}: key_links {cfg.get('key_links')}  ik_seed {cfg.get('ik_seed')}")


# ---------------------------------------------------------------- physics check of the teacher's solutions (MuJoCo)
os.environ["NEW_ARM"] = a.arm
import build_scene_arm as B
mm = B.build_model(); dd = mujoco.MjData(mm)
gp = B.PREFIX + B.gripper_prefix(cfg)
mount = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, B.MOUNT)


def under(b):
    while b > 0:
        if b == mount:
            return True
        b = mm.body_parentid[b]
    return False


hinge = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
arm_j = [j for j in range(mm.njnt) if under(mm.jnt_bodyid[j]) and int(mm.jnt_type[j]) in hinge
         and not (mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(gp)][:dof]
qadr = [mm.jnt_qposadr[j] for j in arm_j]
bname = lambda b: mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, b) or ""
is_arm = np.array([under(mm.geom_bodyid[g_]) for g_ in range(mm.ngeom)])
is_grip = np.array([bname(mm.geom_bodyid[g_]).startswith(gp) for g_ in range(mm.ngeom)])
table = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
lim_d = np.degrees(lim)


def physics(Q):
    """per solution: joint margin [deg], arm-link/table, gripper/table, arm self contact (penetration > 1 mm)"""
    out = []
    for q in Q.cpu().numpy():
        dd.qpos[:] = mm.qpos0; dd.qpos[qadr] = q; mujoco.mj_forward(mm, dd)
        lt = gt = sc = False
        for c in dd.contact[:dd.ncon]:
            if c.dist > -0.001:
                continue
            g1, g2 = c.geom1, c.geom2
            if table in (g1, g2):
                o = g2 if g1 == table else g1
                if is_arm[o] and is_grip[o]:
                    gt = True
                elif is_arm[o]:
                    lt = True
            elif is_arm[g1] and is_arm[g2]:
                sc = True
        qd = np.degrees(q)
        mg = np.minimum(qd - lim_d[:, 0], lim_d[:, 1] - qd)
        out.append((mg.min(), lt, gt, sc, mg.argmin() + 1))
    return np.array(out, dtype=float)


g = torch.Generator().manual_seed(0)
U = lambda lo, hi: lo + (hi - lo) * torch.rand(a.n, generator=g)
r_ = U(0.25, a.rmax); az = U(-0.9, 0.9)
P = torch.stack([r_ * torch.cos(az), r_ * torch.sin(az), torch.full((a.n,), a.z)], 1).to(DEV)
yaw = U(-math.pi / 4, math.pi / 4).to(DEV)
res = {}
for k, dy in enumerate((0, 90, 180, -90)):
    q, t, info = T.solve(P, T.intent_down(yaw + math.radians(dy)), iters=200, n_seeds=3)
    ph = physics(q); okn = info["ok"].cpu().numpy()
    safe = okn & (ph[:, 0] >= 3.0) & (ph[:, 1] == 0) & (ph[:, 3] == 0)
    tilt = torch.rad2deg(t.abs()).cpu(); tilt[~torch.from_numpy(safe)] = float("inf")
    res[dy] = tilt
    s_ = okn.astype(bool)
    print(f"[yaw +{dy:4d}] teacher solved {okn.mean():.0%} | of those, in MuJoCo: joint within 3 deg of a limit "
          f"{np.mean(ph[s_, 0] < 3):.0%}, arm link in the table {np.mean(ph[s_, 1] > 0):.0%}, gripper in the table "
          f"{np.mean(ph[s_, 2] > 0):.0%}, arm self-collision {np.mean(ph[s_, 3] > 0):.0%} -> safe {safe.mean():.0%}",
          flush=True)
    near = s_ & (ph[:, 0] < 3)
    if near.any():
        js, cnt = np.unique(ph[near, 4].astype(int), return_counts=True)
        print("          joints within 3 deg of a limit: " + ", ".join(f"joint{j} {c}" for j, c in zip(js, cnt)))
best = torch.stack([res[d] for d in res], 0).min(0).values
r = r_.numpy()
print(f"\n{a.arm}, TCP z {a.z} m, SAFE solutions only (teacher ok + >= 3 deg from every joint limit + no arm/table "
      f"or self contact in MuJoCo): % upright | median tilt | no safe solution")
print("   radius      " + "".join(f"yaw+{d:<4d}            " for d in res) + "best of the 4")
for lo_, hi_ in ((0.25, 0.30), (0.30, 0.35), (0.35, 0.40), (0.40, 0.45), (0.45, 0.50)):
    m = (r >= lo_) & (r < hi_)
    if not m.any():
        continue
    row = f"   {lo_:.2f}-{hi_:.2f}  "
    for tl in list(res.values()) + [best]:
        x = tl[m]; ok = torch.isfinite(x)
        row += f"{(x < 0.5).float().mean():4.0%} {x[ok].median().item() if ok.any() else float('nan'):4.1f}d {(~ok).float().mean():4.0%}   "
    print(row)