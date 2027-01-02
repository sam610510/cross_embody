"""
Screen beam placements for the posture task BEFORE any learning (no images, no decision core).

For each episode: random cube / place / FR3 start pose (the samplers of the data generator and the evals), the
expert's TCP path (generate_fr3_pickplace_data.plan, planned without the beam: only its TCP poses are used),
then FR3 loaded as a new arm (robots.yaml fr3_gc) follows that TCP path with the generic control layer, step by
step, kinematically (no physics), in two conditions:
  none   the control layer knows only the base plane (what TCP-only gives)
  known  the control layer also knows the true beam (condition B*)
Per condition: episodes with any arm-beam penetration, episodes whose TCP could not be followed (> 10 mm).
Plus the start-pose clearance. A placement is usable if (fixed before any learning result):
  start clearance >= 100 mm for every start, none collides in >= 50 %, known collides in <= 10 % and follows the TCP.

  TASK=beam python scripts/beam_screen.py --beams 0.20,0,0.58 0.15,0,0.70 --episodes 30
"""
import argparse
import os
import sys
import time

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PG = os.path.join(R, "fr3_pick_gen", "scripts")
for p in (R, PG, os.path.join(R, "decision_core"), os.path.join(R, "scripts")):
    sys.path.insert(0, p)

ap = argparse.ArgumentParser()
ap.add_argument("--beams", nargs="+", required=True,
                help="boxes 'x,y,z' (half sizes 0.03,0.60,0.03) or 'x,y,z:hx,hy,hz'")
ap.add_argument("--episodes", type=int, default=30)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--stride", type=int, default=2, help="follow every n-th planned step (speed)")
a = ap.parse_args()

os.environ["TASK"] = "beam"
os.environ["NEW_ARM"] = "fr3_gc"
os.environ["EXPERT_CLEAR"] = "0"                  # the expert's TCP path, planned without the beam
argv, sys.argv = sys.argv, [sys.argv[0], "--random_cube", "--random_place", "--no_domain_rand"]
import mujoco  # noqa: E402
import torch  # noqa: E402

import build_scene  # noqa: E402
import generate_fr3_pickplace_data as G  # noqa: E402
sys.argv = argv
from generate_fr3_expert_data import (HOME_Q, INIT_SAMPLE_FRACTION, N_COLLISION_CHECK_TRIES,  # noqa: E402
                                      resolve_joint_and_actuator_ids, sample_random_init)


def run(beam_pos, n_ep, seed, half=None):
    build_scene.BEAM["pos"] = np.asarray(beam_pos, float)
    if half is not None:
        build_scene.BEAM["half"] = np.asarray(half, float)
    import build_scene_arm as A
    from ce.control import base_plane_scene
    from ce.link_radius import ArmView, apply_spheres
    from decision_core.arm_io import SimArm
    from decision_core.generic_control import BoxScene, GenericControl
    from fk_encoder.fk_encoder import FKEncoder
    torch.set_num_threads(4)
    # FR3 scene: samplers + expert plan
    mf = build_scene.build_model(); df = mujoco.MjData(mf)
    jf, qf, _, _, _ = resolve_joint_and_actuator_ids(mf); qf = np.asarray(qf)
    vf = np.array([mf.jnt_dofadr[j] for j in jf]); lo, hi = mf.jnt_range[jf, 0], mf.jnt_range[jf, 1]
    site = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
    oa = mf.jnt_qposadr[mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")]
    fk_fr3 = FKEncoder("fr3", os.path.join(R, "configs", "robots.yaml"), project_root=R, device="cpu")
    # FR3 as a new arm: generic control layer
    m = A.build_model(); d = mujoco.MjData(m)
    arm = SimArm(m, d, "fr3_gc", "cpu", verbose=False)
    enc = FKEncoder("fr3_gc", os.path.join(R, "configs", "robots.yaml"), project_root=R, device="cpu")
    beam_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "beam")
    robot_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm.robot_b and (m.geom_contype[g] | m.geom_conaffinity[g])]
    ft = np.zeros(6)

    def arm_beam(q):
        d.qpos[arm.qadr] = q; mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
        return min(mujoco.mj_geomDistance(m, d, g, beam_g, 1.0, ft) for g in robot_g)

    gcs = {}
    for cond in ("none", "known"):
        gc = GenericControl(enc, arm.lim, arm.wrap, BoxScene(), post_cmp="project", r_link=0.06)
        apply_spheres(m, ArmView(m, "arm_mount", arm.qadr, arm.lim, arm.wrap), gc)
        gc.scene = base_plane_scene()
        if cond == "known":
            gc.scene.set(np.concatenate([gc.scene.c.cpu().numpy(), m.geom_pos[beam_g][None]]),
                         np.concatenate([gc.scene.R.cpu().numpy(), np.eye(3)[None]]),
                         np.concatenate([gc.scene.h.cpu().numpy(), m.geom_size[beam_g][None]]))
            gc.scene.names = list(gc.scene.names) + ["beam"]
        gcs[cond] = gc
    vst = torch.tensor(arm.vstep, dtype=torch.float32)
    rng = np.random.default_rng(seed); np.random.seed(seed)
    res = {c: [] for c in gcs}; starts = []
    for ep in range(n_ep):
        mujoco.mj_resetData(mf, df)
        cube = np.array([rng.uniform(0.35, 0.65), rng.uniform(-0.2, 0.2), 0.02])
        while True:
            place = np.array([rng.uniform(0.35, 0.65), rng.uniform(-0.2, 0.2), 0.0])
            if np.linalg.norm(place[:2] - cube[:2]) >= 0.12:
                break
        yaw = np.radians(rng.uniform(-45, 45))
        df.qpos[oa:oa + 3] = cube; df.qpos[oa + 3:oa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        q_start = np.asarray(sample_random_init(mf, df, HOME_Q, jf, INIT_SAMPLE_FRACTION, N_COLLISION_CHECK_TRIES))[:7]
        df.qpos[oa:oa + 3] = cube
        segs = G.plan(mf, df, site, qf, vf, lo, hi, q_start, cube, yaw, place)
        if segs is None:
            continue
        Q = np.concatenate([tr for tr, _, _ in segs])[::a.stride]
        with torch.no_grad():
            F = fk_fr3.forward(torch.tensor(np.concatenate([q_start[None], Q]), dtype=torch.float32)).numpy()
        f0 = torch.tensor(F[0])
        for cond, gc in gcs.items():
            q = gc.start(f0[:3], f0[3:9], torch.tensor(arm.seed, dtype=torch.float32),
                         gen=torch.Generator().manual_seed(seed * 1000 + ep))
            if q is None:
                res[cond].append((np.nan, np.nan, False)); continue
            if cond == "none":
                starts.append(arm_beam(q.numpy()))
            dmin, emax = arm_beam(q.numpy()), 0.0
            for f in F[1:]:
                q = gc.solve(q, torch.tensor(f[:3]), torch.tensor(f[3:9]), None, dq_max=vst * a.stride)
                dmin = min(dmin, arm_beam(q.numpy()))
                emax = max(emax, gc.last["pos_mm"])
            res[cond].append((dmin * 1000, emax, True))
    return res, np.array(starts) * 1000


def main():
    for b in a.beams:
        t0 = time.time()
        pb, _, hb = b.partition(":")
        pos = [float(v) for v in pb.split(",")]
        res, st = run(pos, a.episodes, a.seed, [float(v) for v in hb.split(",")] if hb else None)
        line = f"beam {b}: start clearance min {np.nanmin(st):5.0f} median {np.nanmedian(st):5.0f} mm"
        verdict = [np.nanmin(st) >= 100]
        for cond in ("none", "known"):
            r = np.array([x[:2] for x in res[cond] if x[2]], float)
            hit = np.mean(r[:, 0] < 0) if len(r) else np.nan
            lost = np.mean(r[:, 1] > 10) if len(r) else np.nan
            line += f" | {cond}: collide {100 * hit:3.0f}%  TCP>10mm {100 * lost:3.0f}%  (n={len(r)})"
            verdict.append(hit >= 0.5 if cond == "none" else (hit <= 0.1 and lost <= 0.1))
        print(line + f" | usable: {'YES' if all(verdict) else 'no'} {verdict}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
