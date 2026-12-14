"""
FR3 expert demonstrations of the DRAWER task (TASK=drawer, see build_scene.DRAWER and drawer_task.py):
open the drawer by its handle, take the cube out, place it on the tape. The state-based expert of drawer_task.py
is rolled out closed loop in physics (every control step: the rule's next TCP target -> IK -> joint tracker), so
the base demos and later DAgger relabels come from the SAME rules.

Same parquet layout as generate_fr3_pickplace_data.py (observation.state = arm(7) + hand_finger_joint1, action =
arm command(7) + raw gripper command, gripper_closed, object_xyz, goal_xyz (cube start), place_xyz, phase,
phase_name), plus: object_quat (cube orientation: its yaw is random), drawer_open (m), handle_xyz, elbow_xyz /
wrist_xyz (key links, world; the posture labels).
Kept only if the cube ends on the tape (|xy| < 2 cm, resting) with the drawer open and nothing hit the desk.

  TASK=drawer python fr3_pick_gen/scripts/generate_fr3_drawer_data.py --episodes 300
  TASK=drawer MUJOCO_GL=egl python fr3_pick_gen/scripts/generate_fr3_drawer_data.py --episodes 3 --video
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import mujoco

os.environ.setdefault("TASK", "drawer")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_scene as BS                                                      # noqa: E402
from drawer_task import DrawerExpert, GraspPlanner, ik, turn, HOME_Q, LOW_Q, PH                   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--place_x", type=float, nargs=2, default=[0.18, 0.68], help="tape on the table (world x range)")
ap.add_argument("--cams", type=float, nargs="+", default=[0.85, 0.65, 0.50, 0.85, -0.65, 0.50],
                help="positions of the task cameras (x y z per camera; default = render_encode_2cam CAM_A, CAM_B): the "
                     "tape must be seen by all of them, drawer closed AND open, and the cube by one with the drawer open")
ap.add_argument("--place_y", type=float, nargs=2, default=[-0.36, 0.34],
                help="world y range; the tape is redrawn while it lies on the cabinet / the open drawer")
ap.add_argument("--max_steps", type=int, default=3600)
ap.add_argument("--cube_yaw", type=float, default=45.0, help="cube yaw in the drawer: uniform in +- this [deg]")
ap.add_argument("--init_frac", type=float, default=0.15, help="random start: fraction of each joint range around HOME")
ap.add_argument("--init_clear", type=float, default=0.03,
                help="random start: every arm / hand geom at least this far from the table, cabinet and drawer [m]")
ap.add_argument("--out", default="~/cross_embody/fr3_pick_gen/datasets/expert_drawer_v1/data/chunk-000")
ap.add_argument("--video", action="store_true")
ap.add_argument("--video_dir", default="")
ap.add_argument("--max_tries", type=int, default=0, help="stop after this many attempts (0 = until --episodes kept)")
ap.add_argument("--verbose", action="store_true", help="print every phase change")
args = ap.parse_args()
assert BS.TASK == "drawer", "run with TASK=drawer"
D, HALF = BS.DRAWER, BS.OBJECT_HALF_SIZE
CONTROL_HZ, SIM_HZ = 30, 500
SUB = SIM_HZ // CONTROL_HZ
G_OPEN, G_CLOSED = 255.0, 0.0
OUT = Path(os.path.expanduser(args.out))


def start_pose(m, d_chk, qpos_scene, qadr, lo, hi, rng, frac, robot_geoms, obst_geoms, clear, tries=500):
    """random start around HOME (+- frac of each joint range) whose robot geoms all stay >= clear [m] from the
    table / cabinet / drawer -> q (7,), or None"""
    from drawer_task import HOME_Q as _H
    d_chk.qpos[:] = qpos_scene; d_chk.qpos[qadr] = _H
    mujoco.mj_kinematics(m, d_chk); mujoco.mj_comPos(m, d_chk)
    pairs = [(g1, g2) for g1 in robot_geoms for g2 in obst_geoms       # not the base on its mount: pairs already
             if mujoco.mj_geomDistance(m, d_chk, g1, g2, clear, None) >= clear]   # this close at HOME are skipped
    for _ in range(tries):
        q = np.clip(_H + rng.uniform(-1, 1, 7) * frac * (hi - lo) / 2, lo, hi)
        d_chk.qpos[:] = qpos_scene; d_chk.qpos[qadr] = q
        mujoco.mj_kinematics(m, d_chk); mujoco.mj_comPos(m, d_chk)
        if all(mujoco.mj_geomDistance(m, d_chk, g1, g2, clear, None) >= clear for g1, g2 in pairs):
            return q
    return None


def main():
    rng = np.random.default_rng(args.seed); np.random.seed(args.seed)
    m = BS.build_model(); d = mujoco.MjData(m); d_ik = mujoco.MjData(m)
    m.opt.timestep = 1.0 / SIM_HZ
    names = [f"fr3_joint{i}" for i in range(1, 8)]
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    qadr = np.array([m.jnt_qposadr[j] for j in jid]); vadr = np.array([m.jnt_dofadr[j] for j in jid])
    acts = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names]
    g_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "hand_actuator8")
    f_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hand_finger_joint1")]
    f_adr_all = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                 for n in ("hand_finger_joint1", "hand_finger_joint2")]
    lo, hi = m.jnt_range[jid, 0], m.jnt_range[jid, 1]
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
    h_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "handle_site")
    sl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide"); sl_adr = m.jnt_qposadr[sl]
    oj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint"); o_adr = m.jnt_qposadr[oj]
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    b_el = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fr3_link4")
    b_wr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fr3_link6")
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fr3_link0")
    robot_b = {b for b in range(m.nbody) if any(p == root for p in _ancestors(m, b))} | {root}
    fing_b = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("hand_left_finger", "hand_right_finger")}
    desk_b = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("desk", "drawer")}
    handle_g = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("drawer_handle")}
    try:
        from joint_tracker import JointTracker, FR3_TAU
        trk = JointTracker(m, qadr, vadr, FR3_TAU, actuator_ids=acts)
        step = lambda q: trk.step(d, q, SUB)
    except Exception:                                   # no joint_tracker.py (local test): the position actuators
        def step(q):                                    # + gravity compensation, as the joint tracker
            d.ctrl[acts] = q
            for _ in range(SUB):
                d.qfrc_applied[:] = 0
                d.qfrc_applied[vadr] = d.qfrc_bias[vadr]
                mujoco.mj_step(m, d)
    d_chk = mujoco.MjData(m)
    robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in robot_b and m.geom_contype[g] | m.geom_conaffinity[g]]
    obst_geoms = [g for g in range(m.ngeom) if (m.geom_bodyid[g] in desk_b or
                  (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("table"))
                  and m.geom_contype[g] | m.geom_conaffinity[g]]
    GP = GraspPlanner(m, site, qadr, vadr, lo, hi, robot_b, desk_b, f_adr_all,
                      shifts=[BS.DRAWER["R"] @ np.array([0.012, 0.0, 0.0]),        # 1.2 cm towards the cabinet
                              np.array([0.0, 0.0, 0.006])])                        # 6 mm higher (cabinet top)
    E = DrawerExpert(D, HALF, CONTROL_HZ, GP)
    OUT.mkdir(parents=True, exist_ok=True)
    renderer = None
    if args.video:
        import imageio
        m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
        renderer = mujoco.Renderer(m, 720, 960)
        cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(m, cam)
        cam.distance, cam.azimuth, cam.elevation, cam.lookat = 1.35, -150, -32, np.array([0.42, 0.02, 0.06])
        for i in range(m.nlight):                       # video only: bright, soft light (the policy never sees it)
            m.light_diffuse[i] = [0.9, 0.9, 0.9]; m.light_ambient[i] = [0.45, 0.45, 0.45]
            m.light_castshadow[i] = 0
        m.vis.headlight.active = 1; m.vis.headlight.ambient[:] = [0.2] * 3; m.vis.headlight.diffuse[:] = [0.4] * 3
        vdir = Path(os.path.expanduser(args.video_dir or OUT.parent.parent / "videos")); vdir.mkdir(parents=True, exist_ok=True)

    def hit_desk():
        """robot touching the desk / drawer anywhere except the fingers on the handle"""
        for i in range(d.ncon):
            c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for rb, og, ob in ((b1, c.geom2, b2), (b2, c.geom1, b1)):
                if rb in robot_b and ob in desk_b and c.dist < -0.001:
                    if og in handle_g and rb in fing_b:     # fingers on the handle (bar or posts) are fine
                        continue
                    return (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, rb) + "/"
                            + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, og) or str(og)))
        return None

    # ------------------------------------------------------------------ what the task cameras can see
    cams = np.asarray(args.cams, float).reshape(-1, 3)
    d_vis = mujoco.MjData(m)
    desk_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in desk_b}
    gid = np.zeros(1, np.int32)

    def seen(p, opening, cam):
        """no cabinet / drawer geom between the camera and the point (the arm is not counted: it moves)"""
        d_vis.qpos[:] = 0; d_vis.qpos[sl_adr] = -opening
        mujoco.mj_kinematics(m, d_vis)
        v = p - cam; dist = float(np.linalg.norm(v))
        for _ in range(4):                                   # step past hits that do not block (arm, cube, ...)
            r = mujoco.mj_ray(m, d_vis, cam, v / dist, None, 1, -1, gid)
            if r < 0 or r > dist - 0.01:
                return True
            if int(gid[0]) in desk_geoms:
                return False
            cam = cam + v / dist * (r + 0.002); v = p - cam; dist = float(np.linalg.norm(v))
        return True

    def tape_seen(place):
        pts = [place + [dx, dy, 0.001] for dx, dy in ((0, 0), (0.03, 0.03), (0.03, -0.03), (-0.03, 0.03), (-0.03, -0.03))]
        return all(seen(pt, op, c) for c in cams for op in (0.0, D["open"]) for pt in pts)

    kept, tried, t0, n_frames, meta = 0, 0, time.time(), 0, []
    fail = {}
    while kept < args.episodes and not (args.max_tries and tried >= args.max_tries):
        tried += 1
        mujoco.mj_resetData(m, d)
        ix0, ix1 = D["in_x"]
        cube_l = np.array([rng.uniform(ix0 + HALF + 0.01, ix1 - HALF - 0.01),
                           rng.uniform(-D["in_y"] + HALF + 0.01, D["in_y"] - HALF - 0.01), D["bottom_z"] + HALF])
        cube = BS.drawer_to_world(cube_l)
        for _ in range(500):                            # tape: on the table, off the cabinet and the open drawer,
            place = np.array([rng.uniform(*args.place_x), rng.uniform(*args.place_y), 0.0])   # seen by every camera
            pl = BS.drawer_from_world(place)
            if not (-D["open"] - 0.08 < pl[0] < D["board_x1"] + 0.05 and abs(pl[1]) < D["board_y"] + 0.06) \
                    and np.linalg.norm(place[:2] - cube[:2]) > 0.12 and tape_seen(place):
                break
        else:
            fail["tape hidden (redrawn)"] = fail.get("tape hidden (redrawn)", 0) + 1
            tried -= 1
            continue
        cyaw = np.radians(rng.uniform(-args.cube_yaw, args.cube_yaw))
        # task distribution: only cube poses the FR3 CAN grasp once the drawer is open (a collision-free face-aligned
        # grasp exists); others are redrawn -- the same check the expert's grasp planner makes later
        qw = d.qpos.copy(); qw[sl_adr] = -D["open"]
        qw[o_adr:o_adr + 3] = BS.drawer_to_world(cube_l - [D["open"], 0, 0]); qw[o_adr + 3:o_adr + 7] = [np.cos(cyaw / 2), 0, 0, np.sin(cyaw / 2)]
        Rc0 = np.array([[np.cos(cyaw), -np.sin(cyaw), 0], [np.sin(cyaw), np.cos(cyaw), 0], [0, 0, 1]])
        c_open = qw[o_adr:o_adr + 3].copy()             # cube in the open drawer: top seen by a camera at least
        if not any(seen(c_open + [0, 0, HALF], D["open"], c) for c in cams):
            fail["cube hidden (redrawn)"] = fail.get("cube hidden (redrawn)", 0) + 1
            tried -= 1
            continue
        if GP.plan(qw, qw[o_adr:o_adr + 3].copy(), Rc0) is None:
            fail["no grasp (redrawn)"] = fail.get("no grasp (redrawn)", 0) + 1
            tried -= 1
            continue
        d.qpos[o_adr:o_adr + 3] = cube; d.qpos[o_adr + 3:o_adr + 7] = [np.cos(cyaw / 2), 0, 0, np.sin(cyaw / 2)]
        q0 = start_pose(m, d_chk, d.qpos.copy(), qadr, lo, hi, rng, args.init_frac, robot_geoms, obst_geoms,
                        args.init_clear)
        if q0 is None:
            raise RuntimeError(f"no collision-free start within --init_frac {args.init_frac}")
        d.qpos[qadr] = q0; d.ctrl[acts] = d.qpos[qadr]; d.ctrl[g_act] = G_OPEN
        mujoco.mj_forward(m, d)
        for _ in range(100):                            # let the cube settle in the drawer
            mujoco.mj_step(m, d)
        d.qpos[qadr] = q0; d.qvel[vadr] = 0.0      # the settle steps run without gravity compensation:
        mujoco.mj_forward(m, d)                     # put the arm back at its checked start pose
        d.mocap_pos[m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "place_target")]] = place + [0, 0, 0.0004]
        mujoco.mj_forward(m, d)
        rows, frames, closed, f_prev, why, hit = [], [], False, float(d.qpos[f_adr]), None, None
        q_cmd = d.qpos[qadr].copy(); lifting = False; done_n = 0
        for t in range(args.max_steps):
            p = d.site_xpos[site].copy(); Rm = d.site_xmat[site].reshape(3, 3).copy()
            f = float(d.qpos[f_adr]); moving = abs(f - f_prev) > 4e-4      # (a squeezed fin creeps ~1e-4 per step)
            Rc = d.xmat[obj].reshape(3, 3)
            s = dict(p=p, R=Rm, closed=closed, settled=(not moving) and f < 0.037, opened=(not moving) and f > 0.038,
                     cube=d.xpos[obj].copy(), cube_R=Rc.copy(), place=place, handle=d.site_xpos[h_site].copy(),
                     open=-float(d.qpos[sl_adr]), lifting=lifting, qpos=d.qpos.copy())
            r = E.rule(s)
            if r is None:
                why = "no grasp" if (E.grasp is None and s["cube_R"][2, 2] > 0.95) else "tipped"; break
            tgt, Rt, g_new, wait, ph, done, vmax = r
            if args.verbose and t % 60 == 0:
                cs = sorted({(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, d.contact[i].geom1) or str(d.contact[i].geom1),
                              mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, d.contact[i].geom2) or str(d.contact[i].geom2))
                             for i in range(d.ncon) if m.geom_bodyid[d.contact[i].geom1] in robot_b
                             or m.geom_bodyid[d.contact[i].geom2] in robot_b})
                if cs:
                    print("      contacts:", cs[:6], [(round(d.contact[i].dist, 4), d.contact[i].pos.round(3).tolist())
                          for i in range(d.ncon)][:2], "hand xpos", d.xpos[mujoco.mj_name2id(m, 1, "hand_hand")].round(3),
                          flush=True)
            if args.verbose and (not rows or rows[-1]["phase"] != ph or t % 60 == 0):
                print(f"    t={t:4d} {PH[ph]:9s} tcp {np.round(p, 3)} tgt {np.round(tgt, 3)} wait {int(wait)} finger {f:.4f} faxis {np.round(Rm[:, 1], 2)} tgt-faxis {np.round(Rt[:, 1], 2)} drawer {s['open']:.3f} cube {np.round(s['cube'], 3)}",
                      flush=True)
            lifting = PH[ph] in ("lift", "out") and closed
            if PH[ph] in ("handle", "pull", "release", "leave"):
                E.grasp = None
            if done:
                done_n += 1
                if done_n > 10:
                    break
            if not wait and g_new == closed:
                p_n = E.move(p, tgt, vmax); R_n = turn(Rm, Rt, E.max_rot)
                # posture reference: the planned grasp posture while reaching into / out of the drawer, else HOME
                ref = E.grasp[3] if (E.grasp is not None and PH[ph] in ("approach", "descend", "close", "lift", "out")) \
                    else HOME_Q
                d_ik.qpos[:] = d.qpos
                q_new, err, _ = ik(m, d_ik, site, qadr, vadr, p_n, R_n, q_cmd, lo, hi, ref, iters=60)
                if err > 0.004:
                    why = f"ik ({PH[ph]})"; break
                q_cmd = q_new
            closed = g_new
            g_raw = G_CLOSED if closed else G_OPEN
            rows.append({"observation.state": np.append(d.qpos[qadr], f).astype(np.float32),
                         "observation.velocity": np.append(d.qvel[vadr], 0.0).astype(np.float32),
                         "action": np.append(q_cmd, g_raw).astype(np.float32), "gripper_closed": float(closed),
                         "object_xyz": d.xpos[obj].astype(np.float32).copy(),
                         "object_quat": d.xquat[obj].astype(np.float32).copy(), "goal_xyz": cube.astype(np.float32),
                         "place_xyz": place.astype(np.float32), "phase": int(ph), "phase_name": PH[ph],
                         "drawer_open": np.float32(s["open"]), "handle_xyz": s["handle"].astype(np.float32),
                         "elbow_xyz": d.xpos[b_el].astype(np.float32).copy(),
                         "wrist_xyz": d.xpos[b_wr].astype(np.float32).copy()})
            f_prev = f
            d.ctrl[g_act] = g_raw
            step(q_cmd)
            if hit is None:
                hit = hit_desk()
                if hit and args.verbose:
                    print(f"    HIT {hit} at t={t} ({PH[ph]}), tcp {np.round(d.site_xpos[site], 3)}, finger {f:.3f}", flush=True)
            if renderer is not None and t % 2 == 0:
                renderer.update_scene(d, camera=cam); frames.append(renderer.render().copy())
        o = d.xpos[obj]
        ok = (why is None and np.linalg.norm(o[:2] - place[:2]) < 0.02 and abs(o[2] - HALF) < 0.01
              and -d.qpos[sl_adr] > D["open"] - 0.01 and hit is None)
        if not ok:
            k = why or (f"hit {hit}" if hit else ("timeout" if len(rows) >= args.max_steps else "place"))
            fail[k] = fail.get(k, 0) + 1
        if renderer is not None:
            vp = vdir / f"drawer_ep{tried:03d}_{'ok' if ok else 'fail'}.mp4"
            imageio.mimsave(vp, frames, fps=CONTROL_HZ // 2)
            print(f"  [video] {vp} ({len(rows)} steps, {len(rows) / CONTROL_HZ:.1f} s) cube x {cube[0]:.3f} -> tilt "
                  f"{np.degrees(E.grasp[2]) if E.grasp is not None else float('nan'):.0f} deg, cube yaw {np.degrees(cyaw):.0f}  "
                  f"{'OK' if ok else 'FAIL ' + str(fail)}")
        if not ok:
            continue
        df = pd.DataFrame(rows)
        df["frame_index"] = np.arange(len(df)); df["episode_index"] = kept
        df["timestamp"] = df["frame_index"] / CONTROL_HZ
        df["index"] = np.arange(n_frames, n_frames + len(df)); df["task_index"] = 0
        df.to_parquet(OUT / f"episode_{kept:06d}.parquet")
        meta.append({"episode_index": kept, "length": len(df), "tasks": ["open the drawer, take the cube out, place it on the tape"]})
        n_frames += len(df); kept += 1
        if kept % 20 == 0 or kept == args.episodes:
            print(f"[{kept}/{args.episodes}] tried {tried} success {kept / tried:.0%} failures {fail} ({time.time() - t0:.0f}s)")
    md = OUT.parent.parent / "meta"; md.mkdir(parents=True, exist_ok=True)
    with open(md / "episodes.jsonl", "w") as fo:
        fo.writelines(json.dumps(e) + "\n" for e in meta)
    with open(md / "info.json", "w") as fo:
        json.dump({"task": "drawer", "fps": CONTROL_HZ, "total_episodes": kept, "total_frames": n_frames,
                   "drawer": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in D.items()}, "state_timing": "observation.state[t] is BEFORE action[t]"}, fo, indent=2)
    print(f"[done] {kept} episodes -> {OUT}  expert success {kept / tried:.0%}  failures {fail}")


def _ancestors(m, b):
    out = []
    while b > 0:
        b = m.body_parentid[b]; out.append(b)
    return out


if __name__ == "__main__":
    main()