"""
Precompute null-space (elbow) variants of every expert episode ONCE, so decision-core
training does not pay for Jacobians / IK every batch.

For each episode and each α in ALPHAS:
  - every state q_t and action a_t is moved along FR3's null-space by α
    (TCP fixed, elbow rotates), direction signs kept continuous along the episode,
  - 3 Gauss-Newton steps restore the TCP exactly,
  - the variant is re-encoded with the frozen Stage-1 W_FR3.
Frames whose TCP moved > 2 mm or that hit a joint limit are marked invalid; the
dataset only uses a variant for a window if all its frames are valid.
--collide (any scene with obstacles, e.g. TASK=drawer): a variant frame is ALSO invalid if the arm comes closer
than --margin to the table / cabinet / drawer than the recorded frame does (the scene state of the frame -- drawer
opening, finger width -- is replayed in MuJoCo; fingers on the handle are allowed). Then the valid variants mark
where the posture is free and where it is constrained, which is what the posture head's variance should learn.
Prints the valid fraction per expert phase.

Output: fr3_pick_gen/datasets/expert_v1/data_latent_ns/chunk-000/episode_*.parquet
        = the original columns + latent_ns{k}, state_ns{k}, action_ns{k}, valid_ns{k}

Run once:  python fr3_pick_gen/scripts/precompute_nullspace.py
           TASK=drawer python fr3_pick_gen/scripts/precompute_nullspace.py --dataset expert_drawer_v1 --collide
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

R = os.path.expanduser("~/cross_embody")
sys.path.insert(0, R)
from decision_core.model import load_frozen_stage1

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--dataset", default="expert_v1", help="folder under fr3_pick_gen/datasets/")
_ap.add_argument("--collide", action="store_true", help="also reject variants that come close to obstacles (MuJoCo)")
_ap.add_argument("--margin", type=float, default=0.01, help="--collide: clearance to the obstacles [m]")
_args = _ap.parse_args()
SRC = os.path.join(R, f"fr3_pick_gen/datasets/{_args.dataset}/data_latent/chunk-000")
DST = os.path.join(R, f"fr3_pick_gen/datasets/{_args.dataset}/data_latent_ns/chunk-000")
ALPHAS = [-1.0, -0.5, 0.5, 1.0]          # rad, joint-space norm of the null-space move
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LIM = torch.tensor([[-2.7437, 2.7437], [-1.7837, 1.7837], [-2.9007, 2.9007],
                    [-3.0421, -0.1518], [-2.8065, 2.8065], [0.5445, 4.5169],
                    [-3.0159, 3.0159]], device=DEV)


def feat(fk, q):
    f = fk.forward(q)
    return torch.cat([f[:, :3], 0.3 * f[:, 3:9]], 1)


def jac(fk, q, eps=1e-4):
    n, d = q.shape
    qq = q.unsqueeze(1).repeat(1, d + 1, 1)
    qq[:, 1:] += eps * torch.eye(d, device=q.device)
    f = feat(fk, qq.reshape(-1, d)).view(n, d + 1, -1)
    return ((f[:, 1:] - f[:, :1]) / eps).transpose(1, 2), f[:, 0]


@torch.no_grad()
def null_dirs(fk, q):
    J, _ = jac(fk, q)
    v = torch.linalg.svd(J).Vh[:, -1, :]
    for t in range(1, len(v)):                       # continuous sign along the episode
        if (v[t] * v[t - 1]).sum() < 0:
            v[t] = -v[t]
    return v


@torch.no_grad()
def move(fk, q, v, alpha):
    f0 = feat(fk, q)
    q2 = q + alpha * v
    for _ in range(3):
        J, f2 = jac(fk, q2)
        q2 = q2 + (torch.linalg.pinv(J, rtol=1e-4) @ (f0 - f2).unsqueeze(-1)).squeeze(-1)
    clamped = ((q2 < LIM[:, 0]) | (q2 > LIM[:, 1])).any(1)
    q2 = torch.max(torch.min(q2, LIM[:, 1]), LIM[:, 0])
    res = (fk.forward(q2)[:, :3] - fk.forward(q)[:, :3]).norm(dim=1)
    return q2, (res < 0.002) & ~clamped


class Collider:
    """robot - obstacle proximity of one frame (arm q, finger width, drawer opening) in the scene of build_scene.py"""

    def __init__(self, margin):
        import mujoco
        sys.path.insert(0, os.path.join(R, "fr3_pick_gen", "scripts"))
        import build_scene as BS
        self.mj = mujoco
        m = self.m = BS.build_model(); self.d = mujoco.MjData(m)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"fr3_joint{i}") for i in range(1, 8)]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.fadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                     for n in ("hand_finger_joint1", "hand_finger_joint2")]
        js = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self.sl = m.jnt_qposadr[js] if js >= 0 else None
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fr3_link0")

        def anc(b):
            out = []
            while b > 0:
                b = m.body_parentid[b]; out.append(b)
            return out
        robot_b = {b for b in range(m.nbody) if root in anc(b)} | {root}
        obj_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.robot_g = {g for g in range(m.ngeom) if m.geom_bodyid[g] in robot_b}
        fing_b = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("hand_left_finger", "hand_right_finger")}
        self.hand_g = {g for g in self.robot_g if m.geom_bodyid[g] in fing_b}
        self.handle_g = {g for g in range(m.ngeom)
                         if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("drawer_handle")}
        self.obst_g = {g for g in range(m.ngeom) if g not in self.robot_g and m.geom_bodyid[g] != obj_b
                       and (m.geom_contype[g] | m.geom_conaffinity[g])}
        for g in self.obst_g:
            m.geom_margin[g] = max(m.geom_margin[g], margin)
        print(f"[collide] margin {1000 * margin:.0f} mm, {len(self.robot_g)} robot geoms vs {len(self.obst_g)} obstacle geoms"
              f"{', drawer' if self.sl is not None else ''}")

    def __call__(self, q, finger, opening):
        """-> {(robot geom, obstacle geom): distance} for pairs closer than the margin"""
        m, d, mj = self.m, self.d, self.mj
        d.qpos[:] = m.qpos0; d.qpos[self.qadr] = q
        d.qpos[self.fadr] = finger
        if self.sl is not None:
            d.qpos[self.sl] = -opening
        mj.mj_kinematics(m, d); mj.mj_collision(m, d)
        out = {}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.obst_g:
                g1, g2 = g2, g1
            if g1 not in self.robot_g or g2 not in self.obst_g:
                continue
            if g1 in self.hand_g and g2 in self.handle_g:               # fingers on the handle: the task itself
                continue
            out[(g1, g2)] = min(out.get((g1, g2), 1.0), float(c.dist))
        return out


def collision_ok(col, q_ref, q_var, fing, opening, ok):
    """per frame: the variant adds no obstacle pair closer than the margin, and no recorded pair gets > 2 mm closer"""
    res = ok.copy()
    for t in np.flatnonzero(ok):
        ref = col(q_ref[t], fing[t], opening[t])
        var = col(q_var[t], fing[t], opening[t])
        res[t] = all(k in ref and v >= ref[k] - 0.002 for k, v in var.items())
    return res


@torch.no_grad()
def main():
    fk, emb, _, _ = load_frozen_stage1(device=DEV)
    os.makedirs(DST, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, "episode_*.parquet")))
    stats = np.zeros(len(ALPHAS))
    col = Collider(_args.margin) if _args.collide else None
    ph_n, ph_ok = {}, {}
    for i, f in enumerate(files):
        df = pd.read_parquet(f)
        st = np.stack(df["observation.state"].values).astype(np.float32)
        ac = np.stack(df["action"].values).astype(np.float32)
        q = torch.tensor(st[:, :7], device=DEV)
        a = torch.tensor(ac[:, :7], device=DEV)
        vq = null_dirs(fk, q)
        Ja, _ = jac(fk, a)
        va = torch.linalg.svd(Ja).Vh[:, -1, :]
        va = va * torch.where((va * vq).sum(1, keepdim=True) < 0, -1.0, 1.0)   # same side as the state
        for k, alpha in enumerate(ALPHAS):
            q2, okq = move(fk, q, vq, alpha)
            a2, oka = move(fk, a, va, alpha)
            z2 = emb(fk.forward(q2)[:, :18])
            st2, ac2 = st.copy(), ac.copy()
            st2[:, :7] = q2.cpu().numpy(); ac2[:, :7] = a2.cpu().numpy()
            df[f"latent_ns{k}"] = list(z2.cpu().numpy())
            df[f"state_ns{k}"] = list(st2)
            df[f"action_ns{k}"] = list(ac2)
            valid = (okq & oka).cpu().numpy()
            if col is not None:
                fing = st[:, 7] if st.shape[1] > 7 else np.zeros(len(st))
                opening = (df["drawer_open"].values.astype(float) if "drawer_open" in df.columns
                           else np.zeros(len(st)))
                valid = collision_ok(col, st[:, :7], st2[:, :7], fing, opening, valid)
                valid &= collision_ok(col, ac[:, :7], ac2[:, :7], fing, opening, valid)
            df[f"valid_ns{k}"] = valid
            stats[k] += float(valid.mean())
            if "phase_name" in df.columns:
                for ph, v in zip(df["phase_name"].values, valid):
                    ph_n[ph] = ph_n.get(ph, 0) + 1; ph_ok[ph] = ph_ok.get(ph, 0) + int(v)
        df.to_parquet(os.path.join(DST, os.path.basename(f)))
        if i % 50 == 0:
            print(f"[{i + 1}/{len(files)}] {os.path.basename(f)}")
    print("valid frame fraction per α:",
          {a: f"{s / len(files):.1%}" for a, s in zip(ALPHAS, stats)})
    if ph_n:
        print("valid fraction per phase (all α) -- low = posture constrained:")
        for ph in ph_n:
            print(f"  {ph:12s} {100 * ph_ok[ph] / ph_n[ph]:5.1f}%  ({ph_n[ph] // len(ALPHAS)} frames)")
    print(f"done -> {DST}")


if __name__ == "__main__":
    main()