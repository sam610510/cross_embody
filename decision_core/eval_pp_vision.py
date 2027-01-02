"""
FR3 pick-and-place, closed loop in MuJoCo, with the VISION decision core (train_pp_vision_e2e.py).

Same control loop as eval_pp_fr3.py (latent history + gripper -> chunk -> temporal ensembling ->
inverse decode -> TCP intent + own IK -> command shaping -> joint tracker), but the cube and the
place point are NOT given: every control step the d435 is rendered, the image encoder turns it into
the cube / tape latents, and the core reads
  cube tokens = cube latents of the last T rendered frames
  goal query  = tape latent of the first frame of the episode (as in training)

Scene appearance per episode as in the training renders (render_episodes.py), or --clean.

--control generic (task-space cores, space = tcp): the GENERIC control layer of eval_drawer.py (generic_control.py,
arm_io.py) -- the same frozen layer for every arm and every task: per step one optimisation of the core's TCP intent
(+ its posture hint if the core has a posture head) + table clearance + joint limits + continuity, inside the
per-step velocity box. Other arms start at a collision-free pose with the FR3 start TCP, its branch chosen with the
FR3 start posture as the hint. --control newarm (default for other arms) = the learned / rule-based NewArm layer.
  ... --robot ur5e_menagerie --control generic --ckpt checkpoints/decision_core_vision_xyz_tcp_..._x3t4.pt

Run (same scene flags as render_episodes.py):
  P="--pick_gen $HOME/cross_embody/fr3_pick_gen/scripts --scene_module build_scene --cam_name d435"
  A="--ee_site tcp_site --cube object --table_geom table_top --width 768 --height 432"
  MUJOCO_GL=egl python decision_core/eval_pp_vision.py --ckpt checkpoints/decision_core_vision_e2e_....pt \
      --episodes 50 $P $A
  ... --target_split holdout --holdout_which place        (place point inside the held-out box)
  ... --video 3                                           (d435 view with overlay, validation_out/)
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import mujoco

R = os.path.expanduser("~/cross_embody")
for p in (R, os.path.join(R, "fr3_pick_gen", "scripts"), os.path.join(R, "vision")):
    sys.path.insert(0, p)
from build_scene import OBJECT_HALF_SIZE
from generate_fr3_expert_data import (resolve_joint_and_actuator_ids, sample_random_init, HOME_Q, CONTROL_HZ,
                                      SIM_HZ, INIT_SAMPLE_FRACTION, N_COLLISION_CHECK_TRIES,
                                      GRIPPER_OPEN, GRIPPER_CLOSED)
from decision_core_dataset import T_HISTORY, PADDING_NOISE_STD
from decision_core.model import load_frozen_stage1, inverse_decode, tcp_ik
from decision_core.model_chunk import ChunkRunner
from decision_core.vision_core import load_vision_core, object_tokens, tcp_tokens, xyz_tokens
from decision_core.anchor_blend import AnchorBlend, add_args as add_anchor_args
from decision_core.new_arm import NewArm, add_args as add_arm_args, scene_flags, robot_entry
from decision_core.vision_dataset import KeypointFilter
from joint_tracker import JointTracker, FR3_TAU, CommandShaper
from object_latent import load_any_encoder
from kp_conf import heatmap_conf
import gen_vision_data as G

ap = argparse.ArgumentParser(allow_abbrev=False)   # --cube etc. belong to the scene flags
ap.add_argument("--ckpt", required=True)
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--steps", type=int, default=900)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--clean", action="store_true", help="no appearance randomization (original colours)")
ap.add_argument("--test_scene", action="store_true",
                help="deployment-like test: the arm keeps its real colours and the camera sits at its nominal "
                     "(calibrated) pose every episode; table / lights / cube colour still vary")
ap.add_argument("--cube_x", type=float, nargs=2, default=[0.30, 0.65])
ap.add_argument("--cube_y", type=float, nargs=2, default=[-0.30, 0.35])
ap.add_argument("--place_x", type=float, nargs=2, default=[0.30, 0.65])
ap.add_argument("--place_y", type=float, nargs=2, default=[-0.30, 0.35])
ap.add_argument("--place_z", type=float, default=0.0)
ap.add_argument("--min_sep", type=float, default=0.12)
ap.add_argument("--holdout_box", type=float, nargs=4, default=[0.44, 0.54, 0.00, 0.15])
ap.add_argument("--target_split", choices=["train", "holdout"], default="train")
ap.add_argument("--holdout_which", choices=["cube", "place", "both"], default="place")
ap.add_argument("--chunk_exec", type=int, default=1)
ap.add_argument("--no_ensemble", action="store_true")
ap.add_argument("--ens_m", type=float, default=0.1)
add_anchor_args(ap)
add_arm_args(ap)
ap.add_argument("--control", choices=["auto", "ik", "generic", "newarm"], default="auto",
                help="auto: FR3 -> ik (tcp_ik), other arms -> newarm; generic = the generic control layer (any arm)")
ap.add_argument("--posture_cmp", choices=["full", "swivel", "project"], default="full",
                help="generic control: compare the posture hint as full key-vector directions, or only the elbow's "
                     "swivel (side of the shoulder->wrist axis), or project (key-vector error projected onto the arm's self-motion)")
ap.add_argument("--r_link", default="0.06", help="generic control: arm link radius [m], or 'auto' (per point, from "
                "the arm model's collision geometry), or 'spheres' (collision spheres per link; ce/link_radius.py)")
ap.add_argument("--perception", choices=["legacy", "taskfree"], default="legacy",
                help="legacy: plane / in-hand rules; taskfree: ce.Perception (no task rules) -- cores trained on tokens_tf")
ap.add_argument("--perc_filt", choices=["none", "kf", "kf2"], default="none",
                help="task-free perception: kf = per-object Kalman filter, confidence-calibrated view noise "
                     "(ce/conf_calib.json from scripts/calib_conf.py) -- the core should be trained on tokens made the same way")
ap.add_argument("--perc_attach", action="store_true",
                help="with --perc_filt kf/kf2: a grasped object moves with the TCP in the filter's prediction step "
                     "(ce.Perception attach=True); the core should be trained on tokens made the same way")
ap.add_argument("--perc_diag", action="store_true",
                help="DIAGNOSTIC (task-free perception): every step, per object: perception mode (triangulated / prior = one "
                     "view / held / rejected), views used, encoder confidence and GEOMETRIC visibility per camera (ray cast "
                     "against the scene incl. the arm), estimation error vs the true position -> table at the end; rows "
                     "saved to logs/perc_diag_pp_<robot>_<posture>_s<seed>.npz")
ap.add_argument("--gc_scene", choices=["table", "none", "base_plane", "base_plane_beam"], default="table",
                help="generic control: obstacles the control layer knows (the table top, or none)")
ap.add_argument("--gc_vlim", type=float, default=1.0, help="generic control: velocity box factor (0 = off)")
ap.add_argument("--gc_threads", type=int, default=2)
ap.add_argument("--posture", choices=["head", "fixed", "none"], default="head",
                help="generic control: posture hint from the core's posture head (if it has one)")
ap.add_argument("--sigma_fixed", type=float, default=0.02)
ap.add_argument("--start_hint", type=int, default=1,
                help="generic control, other arms: choose the start branch with the FR3 start posture as the hint")
ap.add_argument("--smooth", type=float, default=0.5)
ap.add_argument("--accel_steps", type=int, default=8)
ap.add_argument("--video", type=int, default=0, help="save the d435 view of the first N episodes (with --only: of those episodes)")
ap.add_argument("--video_layout", choices=["cam", "composite", "views"], default="cam",
                help="composite (two-camera xyz cores): left = third-person view of arm and task, right = camera A over "
                     "camera B (what the image encoder sees), with a status line; views (two-camera cores): for slides -- "
                     "an overview video that shows both cameras and the task (no sites / TCP marker, no text) and one "
                     "composite: overview + camera A + camera B")
ap.add_argument("--ov_view", type=float, nargs=3, default=[2.3, 180.0, -20.0], metavar=("DIST", "AZIM", "ELEV"),
                help="--video_layout views: overview camera distance [m], azimuth, elevation [deg]")
ap.add_argument("--ov_lookat", type=float, nargs=3, default=[0.35, 0.0, 0.25])
ap.add_argument("--ov_table", choices=["on", "off"], default="off",
                help="--video_layout views: in the overview only (no effect on physics or the two cameras) stretch the table "
                     "top out to the cameras -- the robot-base side stays -- with a leg right under each camera")
ap.add_argument("--view", type=float, nargs=3, default=[1.75, 150.0, -28.0], metavar=("DIST", "AZIM", "ELEV"),
                help="--video_layout composite: third-person camera distance [m], azimuth, elevation [deg]")
ap.add_argument("--fig_dir", default="",
                help="two-camera cores: save perception figures (camera image, DINOv2 PCA, ResNet detail PCA, fused PCA, "
                     "cube / tape heatmaps) at the steps --fig_steps of every episode run (use with --only)")
ap.add_argument("--fig_steps", type=int, nargs="*", default=[0, 60, 120])
ap.add_argument("--overlay", action="store_true",
                help="with --video: draw what the perception gives the core -- cube (red) / tape (green) heatmaps, "
                     "the raw encoder keypoint (circle), the keypoint the core actually gets after the hold (cross), the "
                     "true projection (white dot), confidence and pixel error per object")
ap.add_argument("--from_dataset", choices=["", "train", "val"], default="",
                help="replay the cube / place / start pose of episodes from the decision-core dataset split: 'train' "
                     "fails too = closed-loop compounding; only 'val'/random fails = generalization")
ap.add_argument("--jpeg", type=int, default=92, help="JPEG-compress each frame like the training images (0 = off)")
ap.add_argument("--video_dir", default=None)
ap.add_argument("--reflex", type=float, default=0.0,
                help="emulate the FR3 collision reflex: stop the episode (failure 'collision') when an OPEN gripper / the "
                     "arm presses on the cube or the table with more than this normal force [N] (e.g. 20); 0 = only report")
ap.add_argument("--encoder", default="",
                help="image encoder to use instead of the one the core was trained with (e.g. the REAL_SCENE "
                     "fine-tuned vision/runs/vis_real_fr3/best.pt); the decision core itself is unchanged")
ap.add_argument("--cube_gate_mm", type=float, default=0.0,
                help="coord xyz, OBJECT PERMANENCE while the gripper is open (the cube does not move by itself): a new "
                     "cube position farther than this [mm] from the current one is ignored unless it stays there for "
                     "--cube_gate_n steps (a real push). 0 = off (old behaviour). Deployable: needs nothing but the images")
ap.add_argument("--cube_gate_n", type=int, default=5)
ap.add_argument("--carry_lock", action="store_true",
                help="coord xyz: while the gripper is closed the cube moves with the gripper -> cube = TCP (forward "
                     "kinematics) + the cube-TCP offset at the close, instead of re-triangulating a cube that the "
                     "fingers hide from side cameras. Deployable (joint encoders + the grasp-time estimate)")
ap.add_argument("--encoder_kp", default="",
                help="for an ORACLE-trained core: feed it the keypoints of this image encoder instead of the exact ones "
                     "(visibility 1, no z, no hold) -- same core, real perception")
ap.add_argument("--viewer", action="store_true",
                help="live MuJoCo window (needs a display: run on the server's own screen or ssh -X, with MUJOCO_GL=glfw)")
ap.add_argument("--realtime", type=float, default=1.0, help="with --viewer: playback speed (1 = real time, 0 = as fast as possible)")
ap.add_argument("--succ_mm", type=float, default=10.0,
                help="success = cube within this xy distance of the place point (and resting, gripper open); "
                     "the summary also prints the rate at 20 mm (the old threshold) for comparison")
ap.add_argument("--allow_roll", action="store_true",
                help="count a cube that rolled onto another face but lies flat on the target as a success (old behaviour)")
ap.add_argument("--place_yaw_deg", type=float, default=0.0,
                help="TASK: the place target's yaw is uniform in +- this [deg] (0 = task A, aligned with the world)")
ap.add_argument("--start_yaw_deg", type=float, default=0.0, help="TASK: the cube's start yaw is uniform in +- this [deg]")
ap.add_argument("--succ_yaw_deg", type=float, default=10.0,
                help="success also needs the cube square to the tape: |cube yaw - tape yaw| mod 90 deg below this "
                     "(0 = do not check)")
ap.add_argument("--trace", type=int, default=0,
                help="print a step-by-step trace (every --trace_every steps) for the first N episodes")
ap.add_argument("--trace_every", type=int, default=10)
ap.add_argument("--ep_seed", action="store_true",
                help="re-seed numpy and torch at every episode (start pose, padding noise, IK restarts) so --only N gives the "
                     "same episode as the full run; off = old behaviour (results comparable with earlier logs)")
ap.add_argument("--only", type=int, nargs="*", default=None,
                help="run only these episode indices (same targets / start poses as in the full run), e.g. --only 5 10 13")
REAL = os.environ.get("REAL_SCENE", "0") == "1"
if REAL:     # lab scene: targets only in the usable region (on the diamond table, seen by both webcams, brain range)
    from build_scene import REAL_USABLE_XY as _U
    ap.set_defaults(cube_x=list(_U[:2]), cube_y=list(_U[2:]), place_x=list(_U[:2]), place_y=list(_U[2:]))
args, rest = ap.parse_known_args()
if args.robot != "fr3":                        # same scene, the robots.yaml arm instead of the FR3 (build_scene_arm.py)
    import yaml
    sys.path.insert(0, os.path.join(R, "scripts"))
    import train_stage2_align as _TA
    args.robot = robot_entry(args.robot)
    rest = rest + scene_flags(yaml.safe_load(open(_TA.ROBOTS_YAML))[args.robot])
    os.environ["NEW_ARM"] = args.robot
    if args.from_dataset:
        raise SystemExit("--from_dataset replays FR3 start poses; not available with --robot <new arm>")
g = G.parse_args(rest + ["--n_occ", "0", "--p_distractor", "0"])
# coord = "xyz" cores: two fixed cameras (camera A drives the physics scene, camera B renders a copy of it),
# keypoints triangulated to 3D every step -- the same set-up as vision/render_encode_2cam.py
XYZ = torch.load(os.path.join(R, args.ckpt) if not os.path.isabs(args.ckpt) else args.ckpt, map_location="cpu",
                 weights_only=False)["config"].get("coord", "uv") == "xyz"
gB = None
if XYZ:
    from render_encode_2cam import CAM_A, CAM_B, cam_args, REAL_CAM_NAMES
    from triangulate import triangulate
    g = G.parse_args(rest + ["--n_occ", "0", "--p_distractor", "0"] + cam_args(0, 960, 540))
    gB = G.parse_args(rest + ["--n_occ", "0", "--p_distractor", "0"] + cam_args(1, 960, 540))
    if REAL:
        CAM_A, CAM_B = REAL_CAM_NAMES

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VSTEP = torch.tensor([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26], device=DEV) / CONTROL_HZ
SUB = max(1, round(SIM_HZ / CONTROL_HZ))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def sample_targets(rng):
    x0, x1, y0, y1 = args.holdout_box
    inside = lambda p: x0 < p[0] < x1 and y0 < p[1] < y1
    in_box = lambda z: np.array([rng.uniform(x0, x1), rng.uniform(y0, y1), z])
    for _ in range(10000):
        cube = np.array([rng.uniform(*args.cube_x), rng.uniform(*args.cube_y), OBJECT_HALF_SIZE])
        place = np.array([rng.uniform(*args.place_x), rng.uniform(*args.place_y), args.place_z])
        if args.target_split == "holdout":
            if args.holdout_which in ("cube", "both"):
                cube = in_box(OBJECT_HALF_SIZE)
            if args.holdout_which in ("place", "both"):
                place = in_box(args.place_z)
            ok = args.holdout_which == "both" or not inside(cube if args.holdout_which == "place" else place)
        else:
            ok = not inside(cube) and not inside(place)
        if ok and np.linalg.norm(place[:2] - cube[:2]) >= args.min_sep:
            return cube, place
    raise RuntimeError("could not sample targets")


def load(path):
    core, c = load_vision_core(path, DEV)
    if c.get("oracle_kp") and args.encoder_kp:
        p = args.encoder_kp if os.path.isabs(args.encoder_kp) else os.path.join(R, args.encoder_kp)
        enc, in_hw, _ = load_any_encoder(p, DEV)
        return core, c, enc, in_hw
    if c.get("oracle_kp"):
        return core, c, None, (g.height, g.width)
    if args.encoder:
        c["encoder_ckpt"] = args.encoder if os.path.isabs(args.encoder) else os.path.join(R, args.encoder)
    enc, in_hw, _ = load_any_encoder(c["encoder_ckpt"], DEV)
    return core, c, enc, in_hw


@torch.no_grad()
def main():
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    sc = G.Scene(g)
    m, d = sc.m, sc.d
    scB = G.Scene(gB) if XYZ else None           # second camera: a render-only copy, synced every step
    xyz_now = {"cube": None, "tape": None}
    PERC = [None]
    if args.perception == "taskfree":
        import ce  # noqa: F401
        from ce.perception import Perception
        from ce.datatypes import Detections
        PERC[0] = Perception(["cube", "tape"], 2, 0.3, filt=args.perc_filt, attach=args.perc_attach)
        print("[perception] task-free ce.Perception (no planes, no in-hand rule)")
    if XYZ:
        print(f"[vision] coord xyz: cameras A {CAM_A} and B {CAM_B}, 960x540, triangulated; the 'kp err' numbers "
              f"below are 3D errors in mm")
    if REAL:
        print(f"[scene] REAL_SCENE=1: lab table / webcams; cube x {args.cube_x} y {args.cube_y}, "
              f"place x {args.place_x} y {args.place_y}")
    fk, emb, _, _ = load_frozen_stage1(device=DEV)
    UR = args.robot != "fr3"                               # (UR = any new arm)
    CONTROL = args.control if args.control != "auto" else ("newarm" if UR else "ik")
    if (CONTROL == "newarm" and not UR) or (CONTROL == "ik" and UR):
        raise SystemExit(f"--control {CONTROL} is not for --robot {args.robot}")
    gc, gc_geoms, track, gstats = None, [], [], []
    if CONTROL == "generic":
        from decision_core.arm_io import SimArm
        from decision_core.generic_control import GenericControl, BoxScene
        from fk_encoder.fk_encoder import FKEncoder
        torch.set_num_threads(args.gc_threads)
    if UR and CONTROL == "generic":                       # the generic layer: the arm's own FK / limits / servo only
        arm = SimArm(m, d, args.robot, DEV, CONTROL_HZ, SIM_HZ)
        qadr, vadr, trk = arm.qadr, arm.vadr, arm.trk
        jnt_ids = arm_act = grip_act = g_qadr = lim = None
        tcp_fk = arm.feat
        import build_scene as _BSF                         # FR3 pick scene: the FR3 start sampler (same stream as FR3)
        m_f = _BSF.build_model(); d_f = mujoco.MjData(m_f)
        fj_f = resolve_joint_and_actuator_ids(m_f)[0]
        o_adr_f = m_f.jnt_qposadr[mujoco.mj_name2id(m_f, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")]
    elif UR:                                               # cross-arm: the new arm's joints / tracker / gripper / IK
        arm = NewArm(sc, fk, emb, args, DEV, CONTROL_HZ, SIM_HZ, OBJECT_HALF_SIZE)
        qadr, vadr, trk = arm.qadr, arm.vadr, arm.trk
        jnt_ids = arm_act = grip_act = g_qadr = lim = None
        tcp_fk = arm.tcp                                   # TCP of the arm that is actually there
    else:
        jnt_ids, qadr, arm_act, grip_act, g_qadr = resolve_joint_and_actuator_ids(m)
        qadr = np.asarray(qadr); vadr = np.array([m.jnt_dofadr[j] for j in jnt_ids])
        trk = JointTracker(m, qadr, vadr, FR3_TAU, actuator_ids=arm_act)
        lim = torch.tensor(m.jnt_range[jnt_ids], dtype=torch.float32, device=DEV)
        tcp_fk = fk.forward
    if CONTROL == "generic":
        enc_c = FKEncoder(args.robot if UR else "fr3", os.path.join(R, "configs", "robots.yaml"), project_root=R,
                          device="cpu")
        lim_np = arm.lim if UR else m.jnt_range[jnt_ids].astype(np.float64)
        wrap_np = arm.wrap if UR else np.zeros(len(jnt_ids), bool)
        vst = arm.vstep if UR else VSTEP.cpu().numpy()
        gc = GenericControl(enc_c, lim_np, wrap_np, BoxScene(), post_cmp=args.posture_cmp,
                            r_link=0.06 if args.r_link in ("auto", "spheres") else float(args.r_link))
        if args.r_link == "auto":
            from ce.link_radius import ArmView, apply_auto
            apply_auto(m, ArmView(m, "arm_mount" if UR else "fr3_link0", qadr, lim_np, wrap_np), gc)
        if args.r_link == "spheres":                     # collision spheres per link, from the arm model
            from ce.link_radius import ArmView, apply_spheres
            apply_spheres(m, ArmView(m, "arm_mount" if UR else "fr3_link0", qadr, lim_np, wrap_np), gc)
        if args.gc_scene == "table":
            gc_geoms = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")]
            gc_geoms = [x for x in gc_geoms if x >= 0]
        if args.gc_scene in ("base_plane", "base_plane_beam"):   # z >= 0 in the base frame, no scene geoms
            from ce.control import base_plane_scene
            gc.scene = base_plane_scene(); gc_geoms = []
        if args.gc_scene == "base_plane_beam":            # PRIVILEGED (condition B*): the true beam is given as a box
            bg_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "beam")
            if bg_ < 0:
                raise SystemExit("--gc_scene base_plane_beam needs TASK=beam")
            gc.scene.set(np.concatenate([gc.scene.c.cpu().numpy(), m.geom_pos[bg_][None]]),
                         np.concatenate([gc.scene.R.cpu().numpy(), np.eye(3)[None]]),
                         np.concatenate([gc.scene.h.cpu().numpy(), m.geom_size[bg_][None]]))
            gc.scene.names = list(gc.scene.names) + ["beam"]
        if gc_geoms:
            gc.scene.update_from_mujoco(m, d, gc_geoms)
        print(f"[control] generic ({args.robot}): scene model {args.gc_scene} {len(gc_geoms)} box(es), velocity box "
              f"x{args.gc_vlim}, posture hint {args.posture}, start branch from the FR3 start posture: "
              f"{'yes' if args.start_hint and UR else 'no'}")
    else:
        print(f"[control] {CONTROL} ({args.robot})")
    finger_now = (lambda: arm.finger()) if UR else (lambda: float(d.qpos[g_qadr]) if g_qadr is not None else 0.0)
    o_adr = sc.cube.qadr
    obj = sc.cube.bid
    fing = [m.jnt_qposadr[j] for j in sc.finger_j]
    core, cfg, enc, in_hw = load(args.ckpt)
    K = int(cfg["chunk"])
    runner = ChunkRunner(K, args.chunk_exec, not args.no_ensemble, args.ens_m)
    blend = AnchorBlend(core, args)
    anc_store = [None]
    if blend.on:
        print(f"[anchor] final approach from the anchor head: k={blend.k}, anchor only < {1000 * blend.r_in:.0f} mm, "
              f"residual only > {1000 * blend.r_out:.0f} mm")
    print(f"[vision] {args.ckpt}  K={K}  token {'kp+z' if cfg['use_z'] else 'kp'}  encoder {cfg['encoder_ckpt']} "
          f"input {in_hw}  appearance {'clean' if args.clean else 'randomized'}")
    TS = cfg.get("space", "latent") == "tcp"                # task-space core: TCP in, TCP out, no latent at all
    if CONTROL == "generic" and not TS:
        raise SystemExit("--control generic needs a task-space core (config space = tcp, e.g. x3t4)")
    has_post = bool(getattr(core, "posture_head", False)) and CONTROL == "generic" and args.posture != "none"
    from decision_core.vision_core import REL_M
    if TS:                                                 # the arm's TCP as the decision layer sees it (new arm:
        zarm = lambda q: tcp_fk(q)[0, :9]                  # control-layer tilt / landing offset taken out)
        print("[vision] TASK-SPACE core: TCP history in, TCP chunk out -- no arm latent, the posture is the control layer's")
    else:
        zarm = arm.z if UR else (lambda q: emb(fk.forward(q)[:, :18])[0])
    use_tcp = bool(cfg.get("use_tcp", False))
    OBJ_SET = list(cfg.get("objs") or [])             # object-set core (decision_core.vision_core, --objs cube,tape)
    if OBJ_SET:
        if not XYZ or not TS or any(o not in ("cube", "tape") for o in OBJ_SET) or int(cfg.get("n_extra", 0)):
            raise SystemExit(f"object-set core {OBJ_SET}: needs a task-space xyz core over cube / tape, no extras")
        if blend.on:
            raise SystemExit("object-set core: run with --anchor_mode off (the blend reads the old 2-anchor head)")
        OBJ_IDX = [("cube", "tape").index(o) for o in OBJ_SET]
        print(f"[core] object set {OBJ_SET}")
    rng_t = np.random.default_rng(args.seed + 200)

    ds_eps = []
    if args.from_dataset:
        import glob, pandas as pd
        from decision_core_dataset import _episode_split
        root = os.path.join(R, "fr3_pick_gen", "datasets", cfg["dataset"])
        files = sorted(glob.glob(os.path.join(root, "data", "chunk-000", "episode_*.parquet")))
        tr_f, va_f = _episode_split(files)
        for fpath in (tr_f if args.from_dataset == "train" else va_f)[:args.episodes]:
            dfe = pd.read_parquet(fpath, columns=["observation.state", "object_xyz", "place_xyz"])
            ds_eps.append(dict(q0=np.asarray(dfe["observation.state"].iloc[0], np.float64)[:7],
                               cube=np.asarray(dfe["object_xyz"].iloc[0], np.float64),
                               place=np.asarray(dfe["place_xyz"].iloc[0], np.float64)))
        print(f"[vision] replaying {len(ds_eps)} {args.from_dataset} episodes (cube, place, start pose)")
    hold = float(cfg.get("hold_thr", 0.0))
    print(f"[vision] visibility = {cfg.get('vis_source', 'vis')}; hold last confident cube keypoint below {hold}, "
          f"JPEG {args.jpeg or 'off'}")
    last_uv = [None]
    jump = float(cfg.get("jump_px", 0.0))
    kpf = KeypointFilter(thr=hold, jump_px=jump, wh=(g.width, g.height)) if jump > 0 else None
    gstate = [False]                                      # gripper commanded closed (for the filter)
    if kpf is not None:
        print(f"[vision] object-permanence filter: conf >= {hold}, jump <= {jump:.0f} px while the gripper is open")
    ep_video = [False]
    dbg = {}

    def overlay(rgb, step, grip_closed, tape_goal_uv):
        """perception debug frame: heatmaps + keypoints + true projections"""
        from PIL import Image, ImageDraw
        H_, W_ = rgb.shape[:2]
        img = rgb.astype(np.float32)
        if "prob" in dbg:
            for k, col in ((0, (255, 40, 40)), (1, (40, 255, 40))):
                h = dbg["prob"][k]; h = h / (h.max() + 1e-12)
                h = np.asarray(Image.fromarray((h * 255).astype(np.uint8)).resize((W_, H_), Image.BILINEAR)) / 255.0
                a = (0.6 * h)[..., None]
                img = img * (1 - a) + np.array(col, np.float32) * a
        im = Image.fromarray(img.clip(0, 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
        Kc = G.intrinsics(g.width, g.height, m.cam_fovy[sc.cam])
        true = [G.project(p, d.cam_xpos[sc.cam], d.cam_xmat[sc.cam], Kc)[0] for p in (d.xpos[obj], sc.tape.pos(d))]
        sx, sy = W_ / g.width, H_ / g.height
        lines = [f"t {step:4d}  gripper {'CLOSED' if grip_closed else 'open'}"]
        for k, (name, col) in enumerate((("cube", (255, 80, 80)), ("tape", (80, 255, 80)))):
            tx, ty = true[k][0] * sx, true[k][1] * sy
            dr.ellipse([tx - 3, ty - 3, tx + 3, ty + 3], fill=(255, 255, 255))
            if "uv_raw" in dbg:
                rx, ry = dbg["uv_raw"][k][0] * W_, dbg["uv_raw"][k][1] * H_
                dr.ellipse([rx - 8, ry - 8, rx + 8, ry + 8], outline=col, width=2)
                ux, uy = (dbg["uv_used"][k] if k == 0 else tape_goal_uv) * [W_, H_]
                dr.line([ux - 9, uy, ux + 9, uy], fill=(255, 255, 0), width=2)
                dr.line([ux, uy - 9, ux, uy + 9], fill=(255, 255, 0), width=2)
                held = k == 0 and np.abs(dbg["uv_used"][0] - dbg["uv_raw"][0]).max() > 1e-6
                lines.append(f"{name}: conf {dbg['conf'][k]:.2f}  raw err {np.hypot(rx - tx, ry - ty) / sx:5.1f}px  "
                             f"core gets err {np.hypot(ux - tx, uy - ty) / sx:5.1f}px" + ("  HOLD" if held else "")
                             + ("  (goal = first frame)" if k == 1 else ""))
        for i, t_ in enumerate(lines):
            dr.rectangle([4, 4 + 16 * i, 8 + 7 * len(t_), 19 + 16 * i], fill=(0, 0, 0))
            dr.text((6, 5 + 16 * i), t_, fill=(255, 255, 255))
        return np.asarray(im)

    def tcp_tok(q):                     # TCP of the shared FK, projected with the (calibrated) camera
        if XYZ:                         # ... or, with two cameras, the TCP position itself
            return tcp_tokens((arm.enc if CONTROL == "generic" else arm.enc_u) if UR else fk, q, None, None, None,
                              cfg["n_freq"], coord="xyz")[0]
        Kc = torch.tensor(G.intrinsics(g.width, g.height, m.cam_fovy[sc.cam]), dtype=torch.float32, device=DEV)
        cp = torch.tensor(d.cam_xpos[sc.cam], dtype=torch.float32, device=DEV)
        cx = torch.tensor(d.cam_xmat[sc.cam], dtype=torch.float32, device=DEV)
        return tcp_tokens(fk, q, cp[None], cx[None], Kc[None], cfg["n_freq"])[0]

    T = int(cfg.get("t_history", T_HISTORY))
    kp_only = bool(cfg.get("oracle_kp", False)) and bool(args.encoder_kp)   # oracle core, encoder keypoints
    oracle = bool(cfg.get("oracle_kp", False)) and not kp_only
    if kp_only:
        print(f"[vision] oracle-trained core fed with ENCODER keypoints ({args.encoder_kp}), vis = 1, no z")
    if oracle:
        print("[vision] ORACLE keypoints (exact projections, no image, no encoder) -- diagnostic upper bound")

    gate = {"acc": None, "cand": None, "n": 0, "off": None, "closed": False}

    def cube_filter(q_new):
        """object permanence for the cube (--cube_gate_mm, --carry_lock); returns the position the core gets"""
        tcp = d.site_xpos[sc.ee].copy()
        if gstate[0]:                                          # gripper closed: the cube travels with it
            if not args.carry_lock:
                return q_new
            if gate["off"] is None:
                ref = gate["acc"] if gate["acc"] is not None else (q_new if q_new is not None else tcp)
                gate["off"] = ref - tcp
            gate["closed"] = True
            return tcp + gate["off"]
        if gate["closed"]:                                     # just released: the cube is where it was carried to
            gate["closed"] = False
            if gate["off"] is not None:
                gate["acc"] = tcp + gate["off"]
            gate["off"], gate["cand"], gate["n"] = None, None, 0
        if q_new is None or args.cube_gate_mm <= 0 or gate["acc"] is None:
            if q_new is not None:
                gate["acc"] = q_new
            return gate["acc"]
        r = args.cube_gate_mm / 1000.0
        if np.linalg.norm(q_new - gate["acc"]) <= r:
            gate["acc"], gate["cand"], gate["n"] = q_new, None, 0
        else:                                                  # an outlier -- or the cube really moved
            if gate["cand"] is not None and np.linalg.norm(q_new - gate["cand"]) <= r:
                gate["n"] += 1
            else:
                gate["cand"], gate["n"] = q_new, 1
            if gate["n"] >= args.cube_gate_n:
                gate["acc"], gate["cand"], gate["n"] = gate["cand"], None, 0
        return gate["acc"]

    tgate = {"acc": None, "cand": None, "n": 0}
    tape_dev = [0.0]                                       # largest error of the tape position the core got [mm]
    pdiag, pdiag_t, ep_now, ep_ok = [], [0], [0], {}                               # --perc_diag rows; step counter within the episode

    def geo_seen(s_, p, tol):
        """is point p seen from s_'s camera: nothing on the ray before it (within tol of p) -- arm, gripper, cube..."""
        cpos = s_.d.cam_xpos[s_.cam]; v = np.asarray(p, float) - cpos; dist = float(np.linalg.norm(v))
        gid = np.zeros(1, np.int32)
        r = mujoco.mj_ray(s_.m, s_.d, cpos, v / dist, None, 1, -1, gid)
        return int(r < 0 or r > dist - tol)

    def tape_filter(q_new):
        """the place target never moves: same gate as the cube (--cube_gate_mm), for the whole episode -- the arm
        carrying the cube over it hides it from the side cameras exactly when the placement is decided"""
        if q_new is None or tgate["acc"] is None:
            if q_new is not None:
                tgate["acc"] = q_new
            return tgate["acc"]
        r = args.cube_gate_mm / 1000.0
        if np.linalg.norm(q_new - tgate["acc"]) <= r:
            tgate["acc"], tgate["cand"], tgate["n"] = q_new, None, 0
        else:
            if tgate["cand"] is not None and np.linalg.norm(q_new - tgate["cand"]) <= r:
                tgate["n"] += 1
            else:
                tgate["cand"], tgate["n"] = q_new, 1
            if tgate["n"] >= args.cube_gate_n:
                tgate["acc"], tgate["cand"], tgate["n"] = tgate["cand"], None, 0
        return tgate["acc"]

    def see_xyz():
        mB, dB = scB.m, scB.d
        dB.qpos[:] = d.qpos; mujoco.mj_forward(mB, dB)
        imgs, cams = [], []
        for s_ in (sc, scB):
            s_.r_rgb.update_scene(s_.d, camera=s_.cam, scene_option=s_.opt)
            r_ = s_.r_rgb.render()
            if args.jpeg:
                import io
                from PIL import Image
                buf = io.BytesIO(); Image.fromarray(r_).save(buf, format="JPEG", quality=args.jpeg)
                r_ = np.array(Image.open(buf).convert("RGB"))
            imgs.append(r_)
            cams.append((G.intrinsics(g.width, g.height, s_.m.cam_fovy[s_.cam]), s_.d.cam_xpos[s_.cam].copy(),
                         s_.d.cam_xmat[s_.cam].copy()))
        x = torch.from_numpy(np.stack(imgs)).to(DEV).permute(0, 3, 1, 2).float() / 255.0
        if tuple(x.shape[-2:]) != tuple(in_hw):
            x = F.interpolate(x, size=tuple(in_hw), mode="bilinear", align_corners=False)
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            o = enc(x)
        uv = (o["uv"].float() / torch.tensor([in_hw[1], in_hw[0]], device=DEV)).cpu().numpy() * [g.width, g.height]
        conf = heatmap_conf(o["prob"]).cpu().numpy()                          # (cam, obj)
        toks, vis = [], []
        if PERC[0] is not None:                                # task-free perception (ce.Perception)
            tcp_p = arm.tcp()[0] if (UR and CONTROL == "generic") else d.site_xpos[sc.ee].copy()
            po = PERC[0](Detections(uv, conf), cams, closed=bool(gstate[0]), tcp=tcp_p)
            for k, key in enumerate(("cube", "tape")):
                fresh = po.mode[k] in ("triangulated", "prior")
                if fresh or po.mode[k] == "attached":          # attached: moved with the hand, visibility 0
                    xyz_now[key] = po.xyz[k]
                elif xyz_now[key] is None:
                    xyz_now[key] = np.array([0.475, 0.025, OBJECT_HALF_SIZE])
                v = float(po.vis[k]) if fresh else 0.0
                toks.append(xyz_tokens(torch.tensor(xyz_now[key], dtype=torch.float32, device=DEV),
                                       torch.tensor(v, device=DEV), cfg["n_freq"]))
                vis.append(v)
            if args.perc_diag:
                true_ = {"cube": d.xpos[obj].copy(), "tape": np.asarray(sc.tape.pos(d), float)}
                for k, key in enumerate(("cube", "tape")):
                    tol = OBJECT_HALF_SIZE * 1.5 if key == "cube" else 0.012
                    e_ = float(np.linalg.norm(po.xyz[k] - true_[key]) * 1000) if np.all(np.isfinite(po.xyz[k])) else np.nan
                    pdiag.append((ep_now[0], pdiag_t[0], k, ("triangulated", "prior", "held", "rejected", "none", "attached").index(
                        po.mode[k]) if po.mode[k] in ("triangulated", "prior", "held", "rejected", "none", "attached") else 4,
                        float(po.vis[k]), float(conf[0, k]), float(conf[1, k]), geo_seen(sc, true_[key], tol),
                        geo_seen(scB, true_[key], tol), e_, int(bool(gstate[0])), *np.asarray(po.xyz[k], float),
                        *np.asarray(true_[key], float)))
                pdiag_t[0] += 1
        for k, key in enumerate(() if PERC[0] is not None else ("cube", "tape")):
            plane = (OBJECT_HALF_SIZE if not gstate[0] else None) if k == 0 else 0.0
            pr = xyz_now[key] if (k == 0 and gstate[0] and xyz_now[key] is not None) else None   # cube in the hand
            q_raw, info = triangulate(uv[:, k], conf[:, k], cams, plane_z=plane, min_w=0.3, prior=pr)
            q_ = cube_filter(q_raw) if (k == 0 and (args.cube_gate_mm > 0 or args.carry_lock)) else q_raw
            if k == 1 and args.cube_gate_mm > 0:
                q_ = tape_filter(q_raw)
            if q_ is not None:
                xyz_now[key] = q_; v = len(info["views"]) / 2.0 if q_raw is not None else 0.0
                if k == 0 and args.carry_lock and gstate[0]:
                    v = 1.0        # cube in the hand: its position is known from the arm -> 'seen' for the core
            else:                                                              # not observable: hold the last one
                v = 0.0
                if xyz_now[key] is None:
                    xyz_now[key] = np.array([0.475, 0.025, OBJECT_HALF_SIZE])
            toks.append(xyz_tokens(torch.tensor(xyz_now[key], dtype=torch.float32, device=DEV),
                                   torch.tensor(v, device=DEV), cfg["n_freq"]))
            vis.append(v)
        if xyz_now["tape"] is not None:
            tape_dev[0] = max(tape_dev[0], float(np.linalg.norm(xyz_now["tape"][:2] - np.asarray(sc.tape.pos(d))[:2]) * 1000))
        last_imgs[0] = imgs
        if args.fig_dir:
            if figc[0] in args.fig_steps:
                from vision_figures import dump
                tp = [d.xpos[obj].copy(), np.asarray(sc.tape.pos(d))]
                uvt = np.array([[G.project(pp, cp, cm, Kc)[0] for pp in tp] for (Kc, cp, cm) in cams])
                od = os.path.join(args.fig_dir, f"{args.robot}_ep{figc[1]}_t{figc[0]:03d}")
                pth = dump(enc, x, imgs, uv, conf, uvt, od, xyz=[xyz_now["cube"], xyz_now["tape"]], xyz_true=tp)
                print(f"    [fig] {pth}", flush=True)
            figc[0] += 1
        return torch.stack(toks), torch.tensor(vis, device=DEV), imgs[0]

    last_imgs = [None]
    figc = [0, -1]                                        # (step within the episode, episode) for --fig_dir
    r3 = [None]

    vw = {}                                               # --video_layout views: renderers, options, frames

    def views_frames():
        """clean frames for slides: camera A, camera B (sites hidden) and an overview with both cameras drawn"""
        if not vw:
            m.vis.global_.offwidth = max(m.vis.global_.offwidth, 1280)
            m.vis.global_.offheight = max(m.vis.global_.offheight, 720)
            vw["r_ov"] = mujoco.Renderer(m, 720, 1280)
            cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = args.ov_lookat; cam.distance, cam.azimuth, cam.elevation = args.ov_view
            vw["cam"] = cam
            for key, s_ in (("A", sc), ("B", scB)):
                o_ = mujoco.MjvOption()
                o_.geomgroup[:] = s_.opt.geomgroup; o_.flags[:] = s_.opt.flags
                o_.sitegroup[:] = 0                                              # no TCP / other site markers
                vw["opt" + key] = o_
            o_ = mujoco.MjvOption(); o_.geomgroup[:] = sc.opt.geomgroup; o_.sitegroup[:] = 0
            vw["opt_ov"] = o_
            vw["frames"] = {"cameraA": [], "cameraB": [], "overview": []}
        out = {}
        for key, s_ in (("A", sc), ("B", scB)):
            s_.r_rgb.update_scene(s_.d, camera=s_.cam, scene_option=vw["opt" + key])
            out["camera" + key] = s_.r_rgb.render().copy()
        r = vw["r_ov"]
        tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g.table_geom)
        grow = args.ov_table == "on" and m.geom_type[tg] == mujoco.mjtGeom.mjGEOM_BOX
        if grow:                                               # overview only: stretch the table to the cameras --
            size0, pos0 = m.geom_size[tg].copy(), d.geom_xpos[tg].copy()        # the base side stays where it is
            Rt = d.geom_xmat[tg].reshape(3, 3)
            cams = [np.asarray(s_.d.cam_xpos[s_.cam], np.float64) for s_ in (sc, scB)]
            xb = pos0[0] - size0[0]                                              # base-side edge (unchanged)
            xf = max(pos0[0] + size0[0], max(c[0] for c in cams))
            ylo = min(pos0[1] - size0[1], min(c[1] for c in cams))
            yhi = max(pos0[1] + size0[1], max(c[1] for c in cams))
            m.geom_size[tg][:2] = [(xf - xb) / 2, (yhi - ylo) / 2]
            d.geom_xpos[tg][:2] = [(xf + xb) / 2, (yhi + ylo) / 2]
            if "legs" not in vw:
                top = float(pos0[2] + size0[2]); bot = float(pos0[2] - size0[2])
                floors = [float(d.geom_xpos[i][2]) for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE]
                floor = min(floors) if floors and min(floors) < bot - 0.2 else bot - 0.72
                vw["legs"] = [(c[0], c[1], floor, bot) for c in cams]            # one leg right under each camera
        r.update_scene(d, camera=vw["cam"], scene_option=vw["opt_ov"])
        if grow:                                               # restore before any physics or camera rendering
            m.geom_size[tg] = size0; d.geom_xpos[tg] = pos0
        scn = r.scene
        def add(gtype, size, pos, mat, rgba):
            if scn.ngeom >= scn.maxgeom:
                return
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype, np.asarray(size, np.float64), np.asarray(pos, np.float64),
                                np.asarray(mat, np.float64).flatten(), np.asarray(rgba, np.float32))
            scn.ngeom += 1
        body_c, lens_c = [0.18, 0.18, 0.2, 1.0], [0.05, 0.05, 0.07, 1.0]
        for (s_, tag) in ((sc, [1.0, 0.8, 0.1, 1.0]), (scB, [0.1, 0.8, 1.0, 1.0])):   # a RealSense-like camera model
            pos = np.asarray(s_.d.cam_xpos[s_.cam], np.float64); Rm = np.asarray(s_.d.cam_xmat[s_.cam], np.float64).reshape(3, 3)
            add(mujoco.mjtGeom.mjGEOM_BOX, [0.045, 0.0125, 0.0125], pos, Rm, body_c)          # 90 x 25 x 25 mm body
            for dx in (-0.028, 0.0, 0.028):                                                  # lenses on the front (-z)
                add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0065, 0.002, 0.0], pos + Rm @ np.array([dx, 0.0, -0.0125]), Rm, lens_c)
            add(mujoco.mjtGeom.mjGEOM_BOX, [0.03, 0.004, 0.004], pos + Rm @ np.array([0.0, 0.0165, 0.0]), Rm, tag)  # colour tag
            if not vw.get("printed"):
                fwd = -Rm[:, 2]
                print(f"    [views] camera {'A' if s_ is sc else 'B'} drawn at {np.round(pos, 3).tolist()} m, looking along "
                      f"{np.round(fwd, 2).tolist()} (the camera the encoder uses)", flush=True)
        vw["printed"] = True
        if args.ov_table == "on":                              # legs under the cameras (the table itself: see below)
            leg_c = [0.35, 0.35, 0.37, 1.0]
            for (lx, ly, lb, lt) in vw.get("legs", []):
                add(mujoco.mjtGeom.mjGEOM_BOX, [0.025, 0.025, (lt - lb) / 2], [lx, ly, (lt + lb) / 2], np.eye(3), leg_c)
        out["overview"] = r.render().copy()
        if not vw.get("png"):                                  # first frame as a still, to check the view quickly
            from PIL import Image
            root_ = args.video_dir or os.path.join(R, "validation_out"); os.makedirs(root_, exist_ok=True)
            Image.fromarray(out["overview"]).save(os.path.join(root_, f"{args.robot}_overview_first.png"))
            Image.fromarray(out["cameraA"]).save(os.path.join(root_, f"{args.robot}_cameraA_first.png"))
            vw["png"] = True
        for k_, im in out.items():
            vw["frames"][k_].append(im)

    def views_save(ep):
        import imageio
        from PIL import Image, ImageDraw
        root = args.video_dir or os.path.join(R, "validation_out")
        os.makedirs(root, exist_ok=True)
        F_ = vw["frames"]
        for k_, fr in (("overview", F_["overview"]),):                       # overview alone + the composite
            p_ = os.path.join(root, f"{args.robot}_ep{ep}_{k_}.mp4")
            imageio.mimsave(p_, fr, fps=CONTROL_HZ, quality=8); print(f"    [video] {p_}")
        comp = []
        for a_, b_, c_ in zip(F_["overview"], F_["cameraA"], F_["cameraB"]):
            cv = Image.new("RGB", (1920, 720), (255, 255, 255))
            cv.paste(Image.fromarray(a_), (0, 0))
            cv.paste(Image.fromarray(b_).resize((640, 360), Image.BILINEAR), (1280, 0))
            cv.paste(Image.fromarray(c_).resize((640, 360), Image.BILINEAR), (1280, 360))
            dr = ImageDraw.Draw(cv)
            for (x_, y_, t_, col) in ((8, 8, "overview", (255, 255, 255)), (1288, 8, "camera A", (255, 204, 26)),
                                      (1288, 368, "camera B", (26, 204, 255))):
                dr.rectangle([x_ - 4, y_ - 4, x_ + 8 * len(t_) + 4, y_ + 14], fill=(0, 0, 0)); dr.text((x_, y_), t_, fill=col)
            comp.append(np.asarray(cv))
        p_ = os.path.join(root, f"{args.robot}_ep{ep}_composite.mp4")
        imageio.mimsave(p_, comp, fps=CONTROL_HZ, quality=8); print(f"    [video] {p_}")
        for k_ in F_:
            F_[k_] = []

    def composite(step, grip_closed, place):
        """left: third-person view (720x540); right: camera A over camera B (480x270 each)"""
        from PIL import Image, ImageDraw
        if r3[0] is None:
            r3[0] = mujoco.Renderer(m, 540, 720)
            cam3 = mujoco.MjvCamera(); cam3.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam3.lookat[:] = [0.45, 0.02, 0.12]; cam3.distance, cam3.azimuth, cam3.elevation = args.view
            r3.append(cam3)
        r3[0].update_scene(d, camera=r3[1]); left = Image.fromarray(r3[0].render())
        right = Image.new("RGB", (480, 540))
        for k, im in enumerate(last_imgs[0] or []):
            right.paste(Image.fromarray(im).resize((480, 270), Image.BILINEAR), (0, 270 * k))
        canvas = Image.new("RGB", (1200, 540)); canvas.paste(left, (0, 0)); canvas.paste(right, (720, 0))
        dr = ImageDraw.Draw(canvas)
        cp = 1000 * np.linalg.norm(d.xpos[obj][:2] - place[:2])
        tl = f"  tilt {arm.tilt:+.0f} deg" if UR and getattr(arm, "tilt", 0.0) else ""
        lines = [f"{'FR3' if not UR else args.robot}   step {step:4d}   gripper {'CLOSED' if grip_closed else 'open'}"
                 f"   cube -> target {cp:5.1f} mm{tl}"]
        for i, t_ in enumerate(lines):
            dr.rectangle([4, 4 + 18 * i, 10 + 7 * len(t_), 21 + 18 * i], fill=(0, 0, 0)); dr.text((7, 6 + 18 * i), t_, fill=(255, 255, 255))
        for k, nm in enumerate(("camera A", "camera B")):
            dr.rectangle([724, 4 + 270 * k, 790, 19 + 270 * k], fill=(0, 0, 0)); dr.text((727, 5 + 270 * k), nm, fill=(255, 255, 0))
        return np.asarray(canvas)

    def cube_err():
        """error of the cube position the core gets: px (uv cores) or 3D mm (xyz cores)"""
        if XYZ:
            return float(np.linalg.norm(xyz_now["cube"] - d.xpos[obj]) * 1000)
        Kc_ = G.intrinsics(g.width, g.height, m.cam_fovy[sc.cam])
        uvt = G.project(d.xpos[obj], d.cam_xpos[sc.cam], d.cam_xmat[sc.cam], Kc_)[0]
        return float(np.linalg.norm((ch_ref[0][-1][:2].cpu().numpy() + 1) / 2 * [g.width, g.height] - uvt))
    ch_ref = [None]

    def see():
        if XYZ:
            return see_xyz()
        if oracle:
            Kc = G.intrinsics(g.width, g.height, m.cam_fovy[sc.cam])
            uvs = [G.project(p, d.cam_xpos[sc.cam], d.cam_xmat[sc.cam], Kc)[0] / [g.width, g.height]
                   for p in (d.xpos[obj], sc.tape.pos(d))]
            uv = torch.tensor(np.stack(uvs), dtype=torch.float32, device=DEV)
            vis = torch.ones(2, device=DEV)
            rgb = None
            if ep_video[0]:
                sc.r_rgb.update_scene(d, camera=sc.cam, scene_option=sc.opt); rgb = sc.r_rgb.render()
            return object_tokens(uv, vis, torch.zeros(2, 0, device=DEV), cfg["n_freq"], False).to(DEV), vis, rgb
        sc.r_rgb.update_scene(d, camera=sc.cam, scene_option=sc.opt)
        rgb = sc.r_rgb.render()
        if args.jpeg:
            import io
            from PIL import Image
            buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format="JPEG", quality=args.jpeg)
            rgb = np.array(Image.open(buf).convert("RGB"))
        x = torch.from_numpy(rgb.copy()).to(DEV).permute(2, 0, 1)[None].float() / 255.0
        if tuple(x.shape[-2:]) != in_hw:
            x = F.interpolate(x, size=in_hw, mode="bilinear", align_corners=False)
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            o = enc(x)
        uv = o["uv"].float()[0] / torch.tensor([in_hw[1], in_hw[0]], device=DEV)
        vis = (heatmap_conf(o["prob"])[0] if cfg.get("vis_source") == "conf"
               else torch.sigmoid(o["vis_logit"].float())[0])
        if args.overlay and ep_video[0]:
            dbg["prob"] = o["prob"].float()[0].cpu().numpy(); dbg["uv_raw"] = uv.cpu().numpy().copy()
            dbg["conf"] = heatmap_conf(o["prob"])[0].cpu().numpy()
        z = o["z"].float()[0] if "z" in o else torch.zeros(2, 0, device=DEV)
        if kp_only:
            v1 = torch.ones(2, device=DEV)
            return object_tokens(uv, v1, torch.zeros(2, 0, device=DEV), cfg["n_freq"], False).to(DEV), vis, rgb
        if kpf is not None:
            uv = uv.clone()
            uv[0] = torch.tensor(kpf(uv[0].cpu().numpy(), float(vis[0]), gstate[0]), device=DEV)
        elif hold > 0:                                             # cube covered: keep its last seen keypoint
            if float(vis[0]) >= hold or last_uv[0] is None:
                last_uv[0] = uv[0].clone()
            else:
                uv = uv.clone(); uv[0] = last_uv[0]
        tok = object_tokens(uv, vis, z[:, :cfg["z_dim"]], cfg["n_freq"], cfg["use_z"]).to(DEV)   # (2, tok)
        if args.overlay and ep_video[0]:
            dbg["uv_used"] = uv.cpu().numpy().copy()
        return tok, vis, rgb

    robot_g = set(int(x) for x in sc.robot_geoms)
    cube_g = set(int(x) for x in np.flatnonzero(m.geom_bodyid == obj))
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g.table_geom)
    f6 = np.zeros(6)

    def cube_yaw_now():
        """cube yaw [deg] about its most vertical axis (nan if tipped)"""
        R_ = np.zeros(9); mujoco.mju_quat2Mat(R_, d.xquat[obj]); R_ = R_.reshape(3, 3)
        u_ = int(np.argmax(np.abs(R_[2, :]))); h_ = R_[:, (u_ + 1) % 3]
        return float(np.degrees(np.arctan2(h_[1], h_[0]))) if abs(R_[2, u_]) > 0.95 else np.nan

    def tcp_yaw():
        """gripper yaw [deg]: direction of the TCP x axis in the table plane"""
        X_ = d.site_xmat[sc.ee].reshape(3, 3)[:, 0]
        return float(np.degrees(np.arctan2(X_[1], X_[0])))

    m90 = lambda a: abs((a + 45.0) % 90.0 - 45.0) if np.isfinite(a) else np.nan   # cube is 90 deg symmetric

    beam_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "beam")   # TASK=beam: arm-beam contacts are counted

    def beam_contact():
        """robot geom touching the beam this step: (depth mm, robot body name) or None"""
        if beam_g < 0:
            return None
        best = None
        for i in range(d.ncon):
            c = d.contact[i]; a_, b_ = int(c.geom1), int(c.geom2)
            if beam_g not in (a_, b_):
                continue
            o = b_ if a_ == beam_g else a_
            if o in robot_g and (best is None or -c.dist > best[0]):
                best = (-c.dist * 1000, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[o]))
        return best

    def bump_force():
        """largest normal force robot -> cube (gripper open) and robot -> table, this step [N]"""
        fc = ft = 0.0
        for i in range(d.ncon):
            c = d.contact[i]; a_, b_ = int(c.geom1), int(c.geom2)
            if a_ not in robot_g and b_ not in robot_g:
                continue
            o = b_ if a_ in robot_g else a_
            if o in cube_g or o == tid:
                mujoco.mj_contactForce(m, d, i, f6)
                if o == tid:
                    ft = max(ft, abs(f6[0]))
                else:
                    fc = max(fc, abs(f6[0]))
        return fc, ft

    viewer = None
    if args.viewer:
        import time as _time
        from mujoco import viewer as mj_viewer        # (a plain 'import mujoco.viewer' here would make mujoco local)
        viewer = mj_viewer.launch_passive(m, d)
    res = []
    n_skip = 0                                    # new arm: FR3 starts without a twin pose (failures)
    for ep in range(args.episodes):
        if args.only is not None and ep not in args.only:
            if not ds_eps:
                sample_targets(rng_t)            # keep the target sequence (start poses are exact only with --from_dataset)
            continue
        if args.ep_seed:                                    # per-episode random streams: start pose sampler (numpy),
            torch.manual_seed(1000003 * args.seed + ep)      # padding noise / IK restarts (torch) -> --only N
            np.random.seed((1000003 * args.seed + ep) % 2 ** 32)   # reproduces episode N of the full run exactly
        q_from = None
        if ds_eps:
            Ed = ds_eps[ep % len(ds_eps)]
            cube_np, place, q_from = Ed["cube"], Ed["place"], Ed["q0"]
        else:
            cube_np, place = sample_targets(rng_t)
        ry = np.random.default_rng([args.seed, ep, 77])                        # task: goal / start yaw
        pyaw = float(np.deg2rad(ry.uniform(-args.place_yaw_deg, args.place_yaw_deg)))
        cyaw = float(np.deg2rad(ry.uniform(-args.start_yaw_deg, args.start_yaw_deg)))
        cq = [np.cos(cyaw / 2), 0.0, 0.0, np.sin(cyaw / 2)]
        pyaw_deg = float(np.degrees(pyaw))
        mujoco.mj_resetData(m, d)
        d.qpos[:] = sc.qpos_init
        if args.clean:
            g.no_dr = True
        sc.randomize_appearance(np.random.default_rng([args.seed, ep]), np.random.default_rng([args.seed, ep, 1000]))
        if args.test_scene:
            m.geom_rgba[sc.robot_geoms] = sc.robot_rgba0
            m.cam_pos[sc.cam] = sc.cam_pos0; m.cam_quat[sc.cam] = sc.cam_quat0
        d.qpos[o_adr:o_adr + 3] = cube_np; d.qpos[o_adr + 3:o_adr + 7] = cq
        if UR and CONTROL == "generic":
            # the FR3 start of this episode (same sampler / stream as the FR3 run) -> this arm, same TCP; branch from
            # the FR3 start posture as the hint; collision-free with the table it knows
            mujoco.mj_resetData(m_f, d_f); d_f.qpos[o_adr_f:o_adr_f + 3] = cube_np; mujoco.mj_forward(m_f, d_f)
            q0f = np.asarray(sample_random_init(m_f, d_f, HOME_Q, fj_f, INIT_SAMPLE_FRACTION, N_COLLISION_CHECK_TRIES))
            with torch.no_grad():
                f0s = fk.forward(torch.tensor(q0f[None], dtype=torch.float32, device=DEV))[0].cpu()
            hint0 = (GenericControl.posture_target(f0s[9:15], torch.full((2,), 0.003)) if args.start_hint else None)
            q0 = gc.start(f0s[:3], f0s[3:9], torch.tensor(arm.seed, dtype=torch.float32), posture=hint0,
                          gen=torch.Generator().manual_seed(args.seed * 1000 + ep))
            if q0 is None:
                print(f"  ep{ep:2d}: fail     no {args.robot} start pose for this FR3 start (counted as failure)", flush=True)
                n_skip += 1
                continue
            q0 = q0.numpy().astype(np.float64)
        elif UR:
            q0 = arm.start(cube_np, sample_random_init, HOME_Q, INIT_SAMPLE_FRACTION, N_COLLISION_CHECK_TRIES)
            if q0 is None:                     # the FR3 start has no elbow-up, table-clear twin pose: a failure
                print(f"  ep{ep:2d}: fail     no {args.robot} start pose for this FR3 start (counted as failure)", flush=True)
                n_skip += 1
                continue
        else:
            q0 = (q_from.copy() if q_from is not None else
                  np.asarray(sample_random_init(m, d, HOME_Q, jnt_ids, INIT_SAMPLE_FRACTION, N_COLLISION_CHECK_TRIES)))
        mujoco.mj_resetData(m, d)
        d.qpos[qadr] = q0; d.qpos[o_adr:o_adr + 3] = cube_np; d.qpos[o_adr + 3:o_adr + 7] = cq
        sc.tape.set_pose(m, d, place[0], place[1], pyaw)
        if XYZ:                                   # same world for camera B; its own mount offset
            scB.d.qpos[:] = scB.qpos_init
            scB.randomize_appearance(np.random.default_rng([args.seed, ep]), np.random.default_rng([args.seed, ep, 1000]))
            if args.test_scene:
                scB.m.geom_rgba[scB.robot_geoms] = scB.robot_rgba0
                scB.m.cam_pos[scB.cam] = scB.cam_pos0; scB.m.cam_quat[scB.cam] = scB.cam_quat0
            else:
                rj = np.random.default_rng([args.seed, ep, 3001])
                scB.m.cam_pos[scB.cam] = scB.cam_pos0 + rj.normal(0, gB.cam_pos_std, 3)
                scB.m.cam_quat[scB.cam] = G.quat_mul(scB.cam_quat0, G.small_rot_quat(rj, np.deg2rad(gB.cam_rot_std)))
            scB.m.geom_rgba[scB.robot_geoms] = m.geom_rgba[sc.robot_geoms]
            scB.tape.set_pose(scB.m, scB.d, place[0], place[1], pyaw)
            xyz_now["cube"] = xyz_now["tape"] = None
            if PERC[0] is not None:
                PERC[0].reset()
            gate.update(acc=None, cand=None, n=0, off=None, closed=False)
            tgate.update(acc=None, cand=None, n=0); tape_dev[0] = 0.0; pdiag_t[0] = 0; ep_now[0] = ep
        if UR:
            arm.set_grip(False)
        else:
            d.ctrl[arm_act] = q0
            if grip_act is not None:
                d.ctrl[grip_act] = GRIPPER_OPEN
        mujoco.mj_forward(m, d)

        qt = torch.tensor(np.asarray(q0, np.float32)[None], device=DEV)
        z0 = zarm(qt)
        ep_video[0] = ep < args.video or (args.only is not None and args.video > 0)
        figc[0], figc[1] = 0, ep
        if TS:                                             # motion-free start: 1 mm position padding noise (as trained)
            pn = lambda: torch.cat([torch.randn(3, device=DEV) * 0.001, torch.zeros(6, device=DEV)])
            zh = [z0 + pn() for _ in range(T - 1)] + [z0.clone()]
        else:
            zh = [z0 + torch.randn_like(z0) * PADDING_NOISE_STD for _ in range(T - 1)] + [z0.clone()]
        f0 = finger_now()
        fh = [f0] * T
        last_uv[0] = None
        gstate[0] = False
        if kpf is not None:
            kpf.reset()
        zo, vis0, rgb = see()
        tape_goal = zo[1].clone()                                  # goal: tape token of the first frame
        tape_uv0 = (tape_goal[:2].cpu().numpy() + 1) / 2              # goal keypoint the core keeps (normalized)
        # how wrong is the GOAL the core gets? tape keypoint (first frame) vs the projected tape centre
        Kc0 = G.intrinsics(g.width, g.height, m.cam_fovy[sc.cam])
        uv_tape = G.project(sc.tape.pos(d), d.cam_xpos[sc.cam], d.cam_xmat[sc.cam], Kc0)[0]
        tape_err0 = float(np.linalg.norm((tape_goal[:2].cpu().numpy() + 1) / 2 * [g.width, g.height] - uv_tape))
        if XYZ:
            tape_err0 = float(np.linalg.norm(xyz_now["tape"][:2] - place[:2]) * 1000)
        ch = [(zo[OBJ_IDX] if OBJ_SET else zo[0]).clone() for _ in range(T)]   # cube (or object-set) tokens
        ch_ref[0] = ch
        th = [tcp_tok(qt) for _ in range(T)] if use_tcp else None
        runner.reset()
        shaper = CommandShaper(arm.vstep if UR else VSTEP.cpu().numpy(), args.accel_steps, args.smooth)
        grip_closed, lifted, closes, frames = False, False, 0, []
        ev = {"t_close": None, "t_lift": None, "t_open": None, "close_err": None, "close_xy": None, "close_dz": None, "release_xy": None,
              "dropped": False, "set_down_off": False, "tape_kp": tape_err0, "cube_vis_min": float(vis0[0]), "bump_cube": 0.0, "bump_table": 0.0,
              "beam_steps": 0, "beam_first": None, "beam_depth": 0.0,
              "collision": False, "kp_err": [], "kp_close": None,
              "yaw0": m90(cube_yaw_now() - pyaw_deg), "grip_rel_close": None, "yaw_close": None, "yaw_lift": None, "yaw_open": None}
        for step in range(args.steps):
            qt = torch.tensor(d.qpos[qadr].astype(np.float32)[None], device=DEV)
            f_hist = torch.tensor([fh], dtype=torch.float32, device=DEV)
            hist = torch.stack(zh)[None]; cube_hist = torch.stack(ch)[None]

            def predict():
                o, l = core(hist, f_hist, cube_hist, None if OBJ_SET else tape_goal[None],
                            torch.stack(th)[None] if use_tcp else None)
                if core.last_anc is not None:
                    anc_store[0] = core.last_anc[0].detach()
                o_ = o[0]
                if has_post:                               # posture head -> ensembled with the chunk: [kv(6), sigma(2)]
                    kv_, lv_ = core.last_post
                    o_ = torch.cat([o_, kv_[0], torch.exp(0.5 * lv_[0].clamp(-8, 8)) * REL_M], -1)
                return o_, torch.sigmoid(l[0])
            out, p_c = runner(step, predict)
            if TS:                                                 # the core's output IS the TCP intent
                f_goal = out.reshape(1, -1)[:, :9]
            elif UR:                                               # the virtual FR3 reads the latent
                f_goal = arm.read(out, qt)              # (CONTROL newarm only: generic needs TS)
            else:
                q_goal = inverse_decode(out[None], qt, fk, emb, lo=lim[:, 0], hi=lim[:, 1])
                f_goal = fk.forward(q_goal)                        # TCP intent + own IK (decoder "tcp")
            f_now = tcp_fk(qt)
            tcp_now = f_now[0, :3].cpu().numpy()
            pos_t = f_goal[:, :3]
            if blend.on and XYZ:                                   # final approach: absolute target from the anchor head
                pos_t = blend(f_goal[0, :3], anc_store[0], tcp_now, xyz_now["cube"], xyz_now["tape"], grip_closed)[None]
            rot_t = f_goal[:, 3:9]
            if blend.on and XYZ:                                   # carrying: hold the wrist orientation of the grasp
                rot_t = blend.rot(f_goal[0, 3:9], f_now[0, 3:9], grip_closed)[None]
            if CONTROL == "generic":
                post = None
                if has_post:
                    o2 = out.reshape(1, -1)
                    kv_, sg_ = o2[0, -8:-2], o2[0, -2:]
                    if args.posture == "fixed":
                        sg_ = torch.full_like(sg_, args.sigma_fixed)
                    post = GenericControl.posture_target(kv_.cpu(), sg_.cpu())
                q_goal = gc.solve(qt[0].cpu(), pos_t[0].cpu(), rot_t[0].cpu(), post,
                                  dq_max=(torch.tensor(vst * args.gc_vlim, dtype=torch.float32)
                                          if args.gc_vlim > 0 else None))[None].to(DEV)
                gstats.append((gc.last["pos_mm"], gc.last["clear_mm"], gc.last["ms"]))
            elif UR:
                arm.ctx = {"closed": grip_closed, "alpha": blend.last_alpha}
                q_goal = arm.ik(qt, pos_t, rot_t)
            else:
                q_goal = torch.max(torch.min(tcp_ik(fk, qt, pos_t, rot_t), lim[:, 1]), lim[:, 0])
            new_closed = bool(p_c.item() > 0.5)
            if (ep < args.trace or (args.only is not None and args.trace > 0)) and step % args.trace_every == 0:
                tgt = pos_t[0].cpu().numpy(); cb = d.xpos[obj]
                to_c = cb[:2] - tcp_now[:2]; mv = tgt - tcp_now
                Kc = G.intrinsics(g.width, g.height, m.cam_fovy[sc.cam])
                uv_true = G.project(cb, d.cam_xpos[sc.cam], d.cam_xmat[sc.cam], Kc)[0]
                kp_err = cube_err()
                cosv = float(mv[:2] @ to_c / (np.linalg.norm(mv[:2]) * np.linalg.norm(to_c) + 1e-9))
                print(f"    t{step:4d}  TCP-cube xy {1000 * np.linalg.norm(to_c):6.1f}  TCP z {1000 * tcp_now[2]:6.1f}  "
                      f"cube z {1000 * cb[2]:5.1f} | asked move {1000 * np.linalg.norm(mv):5.1f} mm (xy cos to cube "
                      f"{cosv:+.2f}, dz {1000 * mv[2]:+5.1f}) | p_close {p_c.item():.2f} | cube keypoint err {kp_err:5.1f} px"
                      f" | cube-place xy {1000 * np.linalg.norm(cb[:2] - place[:2]):6.1f} (cos to place "
                      f"{float(mv[:2] @ (place[:2] - cb[:2]) / (np.linalg.norm(mv[:2]) * np.linalg.norm(place[:2] - cb[:2]) + 1e-9)):+.2f})"
                      f" | anchor {blend.last_alpha:.2f}",
                      flush=True)
            if new_closed and not grip_closed and ev["t_close"] is None:
                ev["t_close"] = step; ev["close_err"] = np.linalg.norm(tcp_now - d.xpos[obj]) * 1000
                ev["close_xy"] = np.linalg.norm(tcp_now[:2] - d.xpos[obj][:2]) * 1000
                ev["close_dz"] = (tcp_now[2] - d.xpos[obj][2]) * 1000             # + = TCP above the cube centre
                # cube keypoint the core saw in the last 10 steps before closing (worst frame): occlusion check
                ev["kp_close"] = float(np.max(ev["kp_err"][-10:])) if ev["kp_err"] else None
                ev["grip_rel_close"] = m90(tcp_yaw() - cube_yaw_now())    # gripper vs cube faces when closing
                ev["yaw_close"] = m90(cube_yaw_now() - pyaw_deg)
            if (not new_closed) and grip_closed and ev["t_open"] is None and ev["t_close"] is not None:
                ev["t_open"] = step; ev["release_xy"] = np.linalg.norm(tcp_now[:2] - place[:2]) * 1000
                ev["yaw_open"] = m90(cube_yaw_now() - pyaw_deg)
            closes += int(new_closed and not grip_closed)
            grip_closed = new_closed
            gstate[0] = grip_closed
            q_c = shaper(qt[0].cpu().numpy(), q_goal[0].cpu().numpy())
            if UR:
                arm.set_grip(grip_closed)
            elif grip_act is not None:
                d.ctrl[grip_act] = GRIPPER_CLOSED if grip_closed else GRIPPER_OPEN
            trk.step(d, q_c, SUB)
            with torch.no_grad():                              # tracking: actual TCP vs the core's target
                track.append(float((tcp_fk(torch.tensor(d.qpos[qadr].astype(np.float32)[None], device=DEV))[0, :3]
                                    - pos_t[0]).norm()))
            if viewer is not None:
                if not viewer.is_running():
                    raise SystemExit("[viewer] window closed")
                viewer.sync()
                if args.realtime > 0:
                    _time.sleep(1.0 / (CONTROL_HZ * args.realtime))
            if ev["t_lift"] is None and not grip_closed:          # cube on the table: how far is the cube keypoint off?
                ev["kp_err"].append(cube_err())
            bc_ = beam_contact()
            if bc_ is not None:
                ev["beam_steps"] += 1
                if ev["beam_first"] is None:
                    ev["beam_first"] = (step, bc_[1])
                ev["beam_depth"] = max(ev["beam_depth"], bc_[0])
            fc, ft = bump_force()
            if not grip_closed and ev["t_lift"] is None:           # approach / re-grasp: any push on the cube is a bump
                ev["bump_cube"] = max(ev["bump_cube"], fc)
            ev["bump_table"] = max(ev["bump_table"], ft)
            if args.reflex > 0 and ((not grip_closed and ev["t_lift"] is None and fc > args.reflex) or ft > args.reflex):
                ev["collision"] = True
                break
            cz = d.xpos[obj][2]
            if cz > OBJECT_HALF_SIZE + 0.05 and ev["t_lift"] is None:
                ev["t_lift"] = step; ev["yaw_lift"] = m90(cube_yaw_now() - pyaw_deg)
            if ev["t_lift"] is not None and ev["t_open"] is None:
                # dropped = the cube LEFT the gripper while it was still closed (slipped / fell out)
                if np.linalg.norm(d.xpos[obj] - tcp_now) > 0.04:      # tcp_now: FK TCP at this step
                    ev["dropped"] = True
                # set down off target = still held, but lowered onto the table > 30 mm from the place point
                elif cz < OBJECT_HALF_SIZE + 0.01 and np.linalg.norm(d.xpos[obj][:2] - place[:2]) > 0.03:
                    ev["set_down_off"] = True
            lifted |= cz > OBJECT_HALF_SIZE + 0.05
            qn = torch.tensor(d.qpos[qadr].astype(np.float32)[None], device=DEV)
            zh.pop(0); zh.append(zarm(qn))
            if use_tcp:
                th.pop(0); th.append(tcp_tok(qn))
            fh.pop(0); fh.append(finger_now())
            zo, vis, rgb = see()
            ch.pop(0); ch.append((zo[OBJ_IDX] if OBJ_SET else zo[0]).clone())
            ev["cube_vis_min"] = min(ev["cube_vis_min"], float(vis[0]))
            if ep_video[0]:
                if args.video_layout == "views" and XYZ:
                    views_frames(); frames.append(None)
                elif args.video_layout == "composite" and XYZ:
                    frames.append(composite(step, grip_closed, place))
                else:
                    frames.append(overlay(rgb, step, grip_closed, tape_uv0) if args.overlay else rgb.copy())
            if ev["t_open"] is not None and step >= ev["t_open"] + 45:
                break
        trk.hold(d, int(0.5 * SIM_HZ))
        c = d.xpos[obj].copy()
        err = np.linalg.norm(c[:2] - place[:2]) * 1000
        rest_ok = c[2] < OBJECT_HALF_SIZE + 0.01 and not grip_closed and not ev["collision"]
        Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, d.xquat[obj]); Rm = Rm.reshape(3, 3)
        # the cube is symmetric: ANY face may end up on top (it often rolls 90 deg in an off-centre grasp).
        # Use the cube axis closest to vertical; tipped only if no face is flat on the table.
        up = int(np.argmax(np.abs(Rm[2, :])))
        hx = Rm[:, (up + 1) % 3]                                                                    # a horizontal cube axis
        cube_yaw = np.degrees(np.arctan2(hx[1], hx[0])) if abs(Rm[2, up]) > 0.95 else np.nan        # nan = tipped
        yerr = abs((cube_yaw - pyaw_deg + 45.0) % 90.0 - 45.0) if np.isfinite(cube_yaw) else 90.0     # vs the tape's yaw
        ev["yaw_err"] = float(yerr)
        ev["held_end"] = bool(grip_closed)              # never released: still in the hand at the end
        ev["rolled"] = bool(Rm[2, 2] < 0.95) and not ev["held_end"]   # released, but not on its original bottom face
        if ev["rolled"] and not args.allow_roll:
            rest_ok = False                             # on the real robot a rolled cube ends the task
        ok = err < args.succ_mm and rest_ok and (args.succ_yaw_deg <= 0 or yerr < args.succ_yaw_deg)
        ev["ok20"] = err < 20 and rest_ok
        ev["max_jump"] = float(getattr(arm, "max_jump", float("nan"))) if UR else float("nan")
        ev["n_fb"] = int(getattr(arm, "n_fallback", 0)) if UR else 0
        ev["rest_ok"] = bool(rest_ok)
        res.append((lifted, err, ok, closes, ev)); ep_ok[ep] = bool(ok)
        f = lambda v, u="": "  -  " if v is None else (f"{v:5.1f}{u}" if isinstance(v, float) else f"{v}{u}")
        print(f"  ep{ep:2d}: {'SUCCESS' if ok else 'fail   '}  grasped={'yes' if lifted else 'no '}  "
              f"cube->place {err:6.1f} mm | TCP-cube at close {f(ev['close_err'], ' mm')} (xy {f(ev['close_xy'])}, "
              f"dz {f(ev['close_dz'])}), closes={closes} | "
              f"dropped={'yes' if ev['dropped'] else 'no'} | release xy err {f(ev['release_xy'], ' mm')} | "
              f"steps close/lift/open {f(ev['t_close'])}/{f(ev['t_lift'])}/{f(ev['t_open'])} | bump cube {ev['bump_cube']:5.1f} N "
              f"table {ev['bump_table']:5.1f} N{'  COLLISION STOP' if ev['collision'] else ''} | yaw err {ev['yaw_err']:4.1f} deg (start {f(ev['yaw0'])} grip-vs-cube {f(ev['grip_rel_close'])} close {f(ev['yaw_close'])} lift {f(ev['yaw_lift'])} open {f(ev['yaw_open'])}) | cube kp err "
              f"t0 {ev['kp_err'][0] if ev['kp_err'] else float('nan'):5.1f} med {np.median(ev['kp_err']) if ev['kp_err'] else float('nan'):5.1f} "
              f"before close {f(ev['kp_close'])} px | tape kp err {ev['tape_kp']:5.1f} px"
              + (f" | tape max err {tape_dev[0]:5.1f} mm" if XYZ else "")
              + (f" | largest joint step {ev['max_jump']:5.1f} deg" if np.isfinite(ev['max_jump']) else "")
              + (f" | decoder fallbacks {ev['n_fb']}" if ev["n_fb"] else ""),
              flush=True)
        if frames and args.video_layout == "views" and XYZ:
            views_save(ep)
        elif frames:
            import imageio
            p = os.path.join(args.video_dir or os.path.join(R, "validation_out"), f"{args.robot}_pp_vision_ep{ep}{'_composite' if args.video_layout == 'composite' else ''}.mp4")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            imageio.mimsave(p, frames, fps=CONTROL_HZ); print(f"    [video] {p}")
    gr = np.mean([r[0] for r in res]); s = np.mean([r[2] for r in res]); e = np.array([r[1] for r in res])
    ks = int(sum(r[2] for r in res)); lo, hi = wilson(ks, len(res))
    med = lambda k: np.median([r[4][k] for r in res if r[4][k] is not None]) if any(r[4][k] is not None for r in res) \
        else float("nan")
    print(f"\n  behaviour (medians): TCP-cube at close {med('close_err'):.1f} mm (xy {med('close_xy'):.1f}, "
          f"dz {med('close_dz'):+.1f}), release xy err {med('release_xy'):.1f} mm, "
          f"dropped (slipped out) {100 * np.mean([r[4]['dropped'] for r in res]):.0f}%, set down off target "
          f"{100 * np.mean([r[4]['set_down_off'] for r in res]):.0f}%, single close "
          f"{100 * np.mean([r[3] == 1 for r in res]):.0f}%")
    print(f"  still in the hand at the end (never released): {100 * np.mean([r[4]['held_end'] for r in res]):.0f}% | "
          f"released but rolled / flipped / tipped (not on its original bottom face): "
          f"{100 * np.mean([r[4]['rolled'] for r in res]):.0f}% of episodes"
          f"{' (counted as failure)' if not args.allow_roll else ' (allowed)'}")
    gy = [r[4] for r in res if r[0]]
    if gy:
        mm = lambda k: np.nanmedian([e[k] for e in gy if e[k] is not None]) if any(e[k] is not None for e in gy) else float("nan")
        print(f"  yaw chain (grasped episodes, deg off the tape, mod 90): start {mm('yaw0'):.1f} | gripper vs cube faces at close "
              f"{mm('grip_rel_close'):.1f} | cube at close {mm('yaw_close'):.1f} -> lift {mm('yaw_lift'):.1f} -> open {mm('yaw_open'):.1f} "
              f"-> final {np.median([e['yaw_err'] for e in gy]):.1f}")
    km = np.array([np.median(r[4]["kp_err"]) if r[4]["kp_err"] else np.nan for r in res])
    print(f"  vision: cube keypoint median error per episode > 10 px in {100 * np.nanmean(km > 10):.0f}% of episodes, "
          f"> 50 px in {100 * np.nanmean(km > 50):.0f}%; success among episodes with < 10 px: "
          f"{100 * np.mean([r[2] for r, k in zip(res, km) if k < 10]) if np.any(km < 10) else float('nan'):.0f}%")
    # occlusion check: is a bad grasp position explained by a bad cube keypoint just before the close?
    kc = [(r[4]["kp_close"], r[4]["close_xy"], r[0], r[4]["dropped"]) for r in res if r[4]["kp_close"] is not None]
    if kc:
        for name, sel in (("< 5 px", lambda k: k < 5), (">= 5 px", lambda k: k >= 5)):
            g_ = [x for x in kc if sel(x[0])]
            if g_:
                print(f"  cube keypoint in the 10 steps before the close {name}: {len(g_)} episodes, TCP-cube xy at close "
                      f"median {np.median([x[1] for x in g_]):.1f} mm, grasped {100 * np.mean([x[2] for x in g_]):.0f}%, "
                      f"dropped {100 * np.mean([x[3] for x in g_]):.0f}%")
    # WHY did a grasped episode fail?  one cause per episode, checked in this order
    cause = {"slipped out": 0, "opened early (< 30 steps after lift)": 0, "set down / released off target": 0,
             "never released": 0, "success": 0, "other": 0}
    for r in res:
        e_ = r[4]
        if not r[0]:
            continue
        if r[2]:
            cause["success"] += 1
        elif e_["dropped"]:
            cause["slipped out"] += 1
        elif e_["t_open"] is not None and e_["t_lift"] is not None and e_["t_open"] - e_["t_lift"] < 30:
            cause["opened early (< 30 steps after lift)"] += 1
        elif e_["t_open"] is None:
            cause["never released"] += 1
        elif r[1] >= args.succ_mm:
            cause["set down / released off target"] += 1
        else:
            cause["other"] += 1
    ng = sum(cause.values())
    if ng:
        print(f"  grasped episodes ({ng}): " + ", ".join(f"{k} {v}" for k, v in cause.items() if v))
    # placement: is a far release explained by a wrong GOAL (tape keypoint) or by the core?
    tp = [(r[4]["tape_kp"], r[4]["release_xy"]) for r in res if r[4]["release_xy"] is not None]
    if tp:
        print(f"  goal: tape keypoint error (first frame) median {np.median([r[4]['tape_kp'] for r in res]):.1f} px, "
              f"> 5 px in {100 * np.mean([r[4]['tape_kp'] > 5 for r in res]):.0f}% of episodes")
        for name, sel in (("< 3 px", lambda k: k < 3), (">= 3 px", lambda k: k >= 3)):
            g_ = [x for x in tp if sel(x[0])]
            if g_:
                print(f"  tape keypoint {name}: {len(g_)} releases, TCP-place xy at release median {np.median([x[1] for x in g_]):.1f} mm")
    if beam_g >= 0:
        bs = np.array([r[4]["beam_steps"] for r in res]); hit = bs > 0
        okb = np.array([bool(r[2]) for r in res])
        links = {}
        for r in res:
            if r[4]["beam_first"] is not None:
                links[r[4]["beam_first"][1]] = links.get(r[4]["beam_first"][1], 0) + 1
        print(f"  BEAM: arm-beam contact in {100 * hit.mean():.0f}% of episodes ({hit.sum()}/{len(res)}), success among "
              f"contact-free {100 * okb[~hit].mean() if (~hit).any() else float('nan'):.0f}% / with contact "
              f"{100 * okb[hit].mean() if hit.any() else float('nan'):.0f}% | first link: "
              + ", ".join(f"{k} {v}" for k, v in sorted(links.items(), key=lambda kv: -kv[1])))
    bc = np.array([r[4]["bump_cube"] for r in res]); bt = np.array([r[4]["bump_table"] for r in res])
    print(f"  contacts: open gripper / arm pushed the cube > 5 N in {100 * np.mean(bc > 5):.0f}% of episodes, "
          f"> 20 N in {100 * np.mean(bc > 20):.0f}% (median max {np.median(bc):.1f} N); table > 20 N in "
          f"{100 * np.mean(bt > 20):.0f}%" + (f"; reflex stops ({args.reflex:.0f} N) "
          f"{100 * np.mean([r[4]['collision'] for r in res]):.0f}%" if args.reflex > 0 else ""))
    mj = np.array([r[4].get("max_jump", float("nan")) for r in res])
    if np.isfinite(mj).any():
        print(f"  posture continuity: largest joint change in one control step, median over episodes {np.nanmedian(mj):.1f} deg, "
              f"> 20 deg in {100 * np.nanmean(mj > 20):.0f}% of episodes, > 60 deg in {100 * np.nanmean(mj > 60):.0f}%")
    th = [10, 15, 20, 30]
    print("  success vs placement threshold (cube on the table, released; yaw < "
          f"{args.succ_yaw_deg:.0f} deg / any yaw): " + "  ".join(
              f"{t} mm {100 * np.mean([r[1] < t and r[4]['rest_ok'] and r[4]['yaw_err'] < args.succ_yaw_deg for r in res]):.0f}%"
              f"/{100 * np.mean([r[1] < t and r[4]['rest_ok'] for r in res]):.0f}%" for t in th))
    print(f"[conditions] targets {'dataset/' + args.from_dataset if args.from_dataset else 'random/' + args.target_split}"
          f"{'(' + args.holdout_which + ')' if args.target_split == 'holdout' else ''}, "
          f"appearance {'clean' if args.clean else ('test scene (real arm, nominal camera)' if args.test_scene else 'randomized')}")
    s20 = 100 * np.mean([r[4]["ok20"] for r in res])
    ye = np.array([r[4]["yaw_err"] for r in res if r[1] < 20])
    if len(ye):
        print(f"  placement yaw (episodes with the cube < 20 mm from the place point): median {np.median(ye):.1f} deg, "
              f"p90 {np.percentile(ye, 90):.1f} deg, within {args.succ_yaw_deg:.0f} deg {100 * np.mean(ye < args.succ_yaw_deg):.0f}%")
    print(f"\n==> {args.robot + ' ZERO-SHOT' if UR else 'FR3'} pick-and-place VISION (MuJoCo), n={len(res)}: grasp {100 * gr:.0f}%  success@{args.succ_mm:.0f}mm "
          f"& yaw<{args.succ_yaw_deg:.0f}deg {100 * s:.0f}% ({ks}/{len(res)}, 95% CI {lo:.0f}-{hi:.0f}%)  [success@20mm, no yaw: {s20:.0f}%]  place error median "
          f"{np.median(e):.1f} mm, p90 {np.percentile(e, 90):.1f} mm")
    if track:
        tr = 1000 * np.array(track)
        print(f"  tracking (actual TCP after the step vs the core's target): median {np.median(tr):.1f} mm, "
              f"p90 {np.percentile(tr, 90):.1f}, p99 {np.percentile(tr, 99):.1f}   [control {CONTROL}]")
    if gstats:
        g_ = np.array(gstats)
        print(f"  generic control: TCP residual median {np.median(g_[:, 0]):.2f} mm (p99 {np.percentile(g_[:, 0], 99):.1f}), "
              f"min clearance {np.nanmin(g_[:, 1]):.0f} mm, {np.median(g_[:, 2]):.1f} ms/step")
    if args.perc_diag and pdiag:
        PD_ = np.array(pdiag, float)          # ep, t, obj, mode, vis, confA, confB, geoA, geoB, err_mm, closed
        fn_ = os.path.join(R, "logs", f"perc_diag_pp_{args.robot}_{args.posture}_s{args.seed}.npz")
        np.savez(fn_, rows=PD_, ok=np.array([ep_ok.get(i, False) for i in range(int(PD_[:, 0].max()) + 1)]),
                 cols=np.array("ep t obj mode vis confA confB geoA geoB err_mm closed ex ey ez tx ty tz".split()))
        MODES = ("2-view", "1-view", "held", "rejected", "none", "attached")
        print(f"\n  [perception] {args.robot}: per object | geo = cameras that geometrically see the true point (ray cast "
              f"incl. arm) | mode = what the estimator did | err = estimate vs true position")
        for k, key in enumerate(("cube", "tape")):
            QD_ = PD_[PD_[:, 2] == k]; gv_ = QD_[:, 7] + QD_[:, 8]; er_ = QD_[:, 9]
            print(f"  {key}: steps {len(QD_)} | geo seen by 2/1/0 cams {np.mean(gv_ == 2):4.0%} {np.mean(gv_ == 1):4.0%} "
                  f"{np.mean(gv_ == 0):4.0%} | err median {np.nanmedian(er_):5.1f} p90 {np.nanpercentile(er_, 90):5.1f} "
                  f"p99 {np.nanpercentile(er_, 99):6.1f} mm | steps > 20 mm {np.mean(er_ > 20):4.1%}")
            for mi, mn in enumerate(MODES):
                mk_ = QD_[:, 3] == mi
                if mk_.any():
                    print(f"    {mn:8s} {mk_.mean():5.1%} of steps | err median {np.nanmedian(er_[mk_]):6.1f} p90 "
                          f"{np.nanpercentile(er_[mk_], 90):6.1f} mm | geo 2/1/0 {np.mean(gv_[mk_] == 2):4.0%} "
                          f"{np.mean(gv_[mk_] == 1):4.0%} {np.mean(gv_[mk_] == 0):4.0%} | conf A/B {np.mean(QD_[mk_, 5]):.2f}/"
                          f"{np.mean(QD_[mk_, 6]):.2f}")
            big_ = er_ > 20
            if big_.any():
                # where does a large error START: the mode of the first step of each run of > 20 mm steps
                st_ = np.flatnonzero(big_ & ~np.r_[False, big_[:-1] & (QD_[1:, 0] == QD_[:-1, 0])])
                print(f"    errors > 20 mm start in: " + ", ".join(
                    f"{mn} {np.mean(QD_[st_, 3] == mi):.0%}" for mi, mn in enumerate(MODES) if np.any(QD_[st_, 3] == mi))
                    + f"  ({len(st_)} runs; geo 2/1/0 at start {np.mean(gv_[st_] == 2):.0%} {np.mean(gv_[st_] == 1):.0%} "
                      f"{np.mean(gv_[st_] == 0):.0%})")
        # identity check: is a wrong estimate of one object sitting on the OTHER object (data association error)?
        C_, T_ = PD_[PD_[:, 2] == 0], PD_[PD_[:, 2] == 1]
        for a_, b_, na, nb in ((T_, C_, "tape", "cube"), (C_, T_, "cube", "tape")):
            bg = a_[:, 9] > 20
            if bg.any():
                d_est = 1000 * np.linalg.norm(a_[bg, 11:14] - b_[bg, 14:17], axis=1)   # estimate of a vs TRUE b
                print(f"  {na} errors > 20 mm ({bg.sum()} steps): distance of the {na} estimate to the true {nb} median "
                      f"{np.median(d_est):.0f} mm, < 30 mm in {np.mean(d_est < 30):.0%} of them | estimate height "
                      f"median {1000 * np.median(a_[bg, 13]):.0f} mm (true {na} {1000 * np.median(a_[bg, 16]):.0f} mm)")
        print(f"  rows -> {fn_}")
    if UR:
        lo2, hi2 = wilson(ks, len(res) + n_skip)
        print(f"    {args.robot}: {n_skip} FR3 start poses had no elbow-up twin pose; counting them as failures: success "
              f"{100 * ks / max(1, len(res) + n_skip):.0f}% ({ks}/{len(res) + n_skip}, 95% CI {lo2:.0f}-{hi2:.0f}%)"
              f"  <- compare this one with the FR3 run (same targets, same start poses)")


if __name__ == "__main__":
    main()