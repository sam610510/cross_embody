"""
DRAWER task, closed loop in MuJoCo with the VISION decision core (object set handle / cube / tape, task space):
EVALUATION and DAgger in one rollout loop.

Scene / task distribution = generate_fr3_drawer_data.py (cube in the closed drawer, random position and yaw; tape on
the table, seen by both cameras with the drawer closed and open; only FR3-graspable cube poses). Perception =
render_encode_2cam.py, online: cameras A / B rendered every step (appearance randomized per episode as in the
training renders), encoder -> keypoints + confidence + visibility (--vis_gate) -> triangulation (resting cube: drawer
floor or table plane; cube in the hand: last position; handle: its fixed height) -> held while not observable, never
from the future; cube yaw from both cameras. Control = eval_pp_vision.py's task-space path: TCP chunk -> temporal
ensembling -> object-relative anchor (anchor_blend.py) -> tcp_ik -> command shaping -> joint tracker.

--mode eval    the core controls the whole episode. Per episode: drawer opened, cube taken out, placed, failure cause.
               Success (strict, = the pick-and-place protocol): cube within --succ_mm (10) of the tape centre and its yaw
               within --succ_yaw (10 deg) of the tape's, resting upright, gripper open,
               drawer open, nothing hit the desk (fingers on the handle are fine).
--mode dagger  the core controls, the state-based DrawerExpert (drawer_task.py) INTERVENES: at random onsets (mean
               --dag_every steps) and whenever the TCP stalls (< --stall_mm in --stall_steps, task not done), the expert
               drives for --dag_len steps from wherever the core brought the arm, then hands back. Written like the
               expert data (same columns) to datasets/<--out>/data/chunk-000 + expert_frames.json {episode file:
               [[a, b), ...]} -- vision_dataset.py then trains ONLY on rows whose whole target chunk is expert-driven;
               the core's own rows are history only. Episodes end when the expert gives up (tipped cube) too: the
               intervals before that are kept.
               Then: precompute_latents_pp.py --dataset <out>; render_encode_2cam.py (--vis_gate 0.5) -> <out>/tokens2;
               train_pp_vision.py ... --extra_dataset <out> --init_vision <current core> --select last.

CROSS-ARM (zero-shot, --mode eval): --robot <robots.yaml entry> (ur5e_2f140, kuka_iiwa14, ...) puts that arm in the
same drawer scene (build_scene_arm.py: same desk, drawer, cameras, cube, tape; the FR3 is moved away). The task
distribution and the start TCP are the FR3's (sampled on the FR3 scene, so every arm gets the same episodes for a
seed); the arm starts at a collision-free pose with that TCP. The core is unchanged and reads THIS arm's TCP
(its FK encoder, FR3 rotation convention) and its Franka-equivalent finger value. Control = the GENERIC control
layer (generic_control.py, --control generic, default for other arms): per step one optimisation of TCP intent +
posture hint of the core's posture head (--posture head: weight 1/sigma^2; fixed: --sigma_fixed; none) + obstacle
clearance (desk / drawer / table boxes of the scene, updated every step) + joint limits + continuity. No task rule.
--control generic works for the FR3 too (ablation against tcp_ik).
--replay <dataset> (DIAGNOSTIC, no core, no cameras): the arm follows the TCP path / gripper / posture of the FR3
expert episodes of that dataset (same cube, tape, start TCP) through the same control layer -- what the control
layer of this arm can execute at all (reach, contacts, drawer opened, cube taken out). The placement error is NOT the
point: open loop, the world drifts from the demo (another gripper takes the handle at another point -> the drawer
opens 2-3 cm further -> the FR3 grasp is off-centre on the cube); closed loop, the core sees that.

  cd ~/cross_embody
  TASK=drawer MUJOCO_GL=egl python decision_core/eval_drawer.py --ckpt checkpoints/<drw1>.pt \\
      --encoder vision/runs/visdr/best.pt --episodes 50 --seed 1
  TASK=drawer MUJOCO_GL=egl python decision_core/eval_drawer.py --ckpt ... --encoder ... --mode dagger \\
      --episodes 100 --seed 11 --out expert_drawer_dag1
  TASK=drawer MUJOCO_GL=egl python decision_core/eval_drawer.py --ckpt ... --encoder ... --robot kuka_iiwa14 \\
      --episodes 50 --seed 1                                               (--posture none / fixed: ablations)
  TASK=drawer MUJOCO_GL=egl python decision_core/eval_drawer.py --replay expert_drawer_v1 --robot ur5e_2f140 --episodes 20
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("TASK", "drawer")
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import mujoco

R = os.path.expanduser("~/cross_embody")
for p_ in (R, os.path.join(R, "fr3_pick_gen", "scripts"), os.path.join(R, "vision")):
    sys.path.insert(0, p_)
import build_scene as BS                                                                      # noqa: E402
from drawer_task import DrawerExpert, GraspPlanner, ik, turn, HOME_Q, PH                      # noqa: E402
from decision_core.model import tcp_ik                                                       # noqa: E402
from decision_core.vision_core import load_vision_core, tcp_tokens, xyz_tokens, XYZ_C          # noqa: E402
from decision_core.anchor_blend import AnchorBlend, add_args as add_anchor_args                # noqa: E402
from decision_core.arm_io import SimArm, robot_entry, scene_flags                             # noqa: E402
from decision_core.generic_control import GenericControl, BoxScene
import ce  # noqa: E402,F401  (paths for the packaged modules)                            # noqa: E402
import gen_vision_data as G                                                                   # noqa: E402
from render_encode_2cam import CAM_A, CAM_B, LOOKAT, cam_args, jpeg                           # noqa: E402
from triangulate import triangulate, ray                                                      # noqa: E402
try:
    from decision_core.model_chunk import ChunkRunner                                         # noqa: E402
except ImportError:                                                                           # older layout
    from decision_core.chunk import ChunkRunner                                               # noqa: E402

ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument("--ckpt", default="", help="the vision core (required unless --replay)")
ap.add_argument("--robot", default="fr3", help="fr3 or a robots.yaml entry (cross-arm, zero-shot; --mode eval)")
ap.add_argument("--control", choices=["auto", "ik", "generic"], default="auto",
                help="ik = tcp_ik (the FR3 path so far); generic = generic_control.py; auto = ik for fr3, else generic")
ap.add_argument("--posture", choices=["head", "fixed", "start", "none"], default="head",
                help="generic control, posture hint: head = the core's posture head (direction + its sigma) at the start "
                     "and every step; start = only to choose the start branch; fixed = its direction with --sigma_fixed; "
                     "none = no hint at all")
ap.add_argument("--sigma_fixed", type=float, default=0.02, help="--posture fixed: sigma [key-vector units]")
ap.add_argument("--c_post", type=float, default=0.05, help="generic control: weight of the posture term")
ap.add_argument("--sigma0", type=float, default=0.002, help="generic control: sigma floor of the posture term")
ap.add_argument("--gc_iters", type=int, default=15, help="generic control: LM iterations per control step")
ap.add_argument("--gc_vlim", type=float, default=1.0,
                help="generic control: solve inside the joint box this arm can move per control step (velocity limit x "
                     "this factor; 0 = off: unconstrained solution, rate-limited afterwards by the command shaper)")
ap.add_argument("--perception", choices=["legacy", "taskfree"], default="legacy",
                help="legacy: the per-object rules below (table / drawer floor planes, in-hand prior); taskfree: "
                     "ce.Perception (no task rules) -- use with cores trained on tokens_tf")
ap.add_argument("--gc_scene", choices=["full", "table", "none", "base_plane"], default="full",
                help="generic control: obstacles the CONTROL LAYER knows (full = table + desk + drawer; table = the table "
                     "top only; none). Physics / contact counting and the start-pose check are unchanged -- an experiment on "
                     "how far the posture hint can stand in for a missing scene model")
ap.add_argument("--gc_threads", type=int, default=2, help="generic control: CPU threads (small problem: few is faster)")
ap.add_argument("--posture_cmp", choices=["full", "swivel", "project"], default="full",
                help="generic control: compare the posture hint as full key-vector directions, or only the elbow's "
                     "swivel (side of the shoulder->wrist axis), or project (key-vector error projected onto the arm's self-motion)")
ap.add_argument("--r_link", default="0.06", help="generic control: arm link radius for the clearance [m], or 'auto' "
                "(per point, from the arm model's collision geometry), or 'spheres' (collision spheres per link; "
                "ce/link_radius.py)")
ap.add_argument("--tcp_frac", type=float, default=0.0,
                help="generic control: clearance checked on shoulder->elbow->wrist and this fraction of wrist->TCP (0: the "
                     "hand itself is free -- the task touches the handle / cube)")
ap.add_argument("--replay", default="", help="DIAGNOSTIC: no core; follow the FR3 expert episodes of this dataset")
ap.add_argument("--replay_tol", type=float, default=0.01,
                help="--replay: advance along the expert path only when the TCP is within this of it [m] (or after "
                     "--replay_wait steps), so a slower arm is not left behind")
ap.add_argument("--replay_wait", type=int, default=20)
ap.add_argument("--start_hint", type=int, default=1,
                help="other arms, generic control: choose the start posture (branch) with the core's posture hint "
                     "(replay: the expert's); 0 = lowest-cost collision-free start only")
ap.add_argument("--start_src", choices=["head", "fr3"], default="head",
                help="start-branch hint: head = the core's posture head; fr3 = the FR3 start posture of the episode (no "
                     "posture head needed -- as eval_pp_vision.py). With --posture none: only the start uses it")
ap.add_argument("--replay_start", type=int, default=0, help="--replay: first expert episode (e.g. to trace one)")
ap.add_argument("--perc_attach", action="store_true",
                help="with --perc_filt kf/kf2: a grasped object moves with the TCP in the filter's prediction step")
ap.add_argument("--perc_filt", choices=["none", "kf", "kf2"], default="none",
                help="task-free perception: kf = per-object Kalman filter, confidence-calibrated view noise")
ap.add_argument("--perc_diag", action="store_true",
                help="DIAGNOSTIC: every step, per object: estimation error vs the true position, encoder confidence and the "
                     "GEOMETRIC visibility from each camera (ray cast) -> per-episode / final table: occluded vs visible-but-"
                     "missed vs visible-and-wrong, split by gripper open / closed; rows saved to logs/perc_diag_<tag>.npz")
ap.add_argument("--attach", type=int, default=0,
                help="perception prior (default off): an object within --attach_r of the TCP when the gripper closes moves "
                     "with the hand while closed -- used ONLY when it is not seen by any camera (an observation always "
                     "wins: a missed grasp leaves the object visible where it is); 0 = hold the last observation")
ap.add_argument("--attach_r", type=float, default=0.04)
ap.add_argument("--grip_open", choices=["franka", "full"], default="franka",
                help="other arms: open the gripper only as wide as the Franka hand (default) or fully")
ap.add_argument("--replay_sigma", type=float, default=0.02, help="--replay: sigma of the expert's posture hint")
ap.add_argument("--encoder", default="vision/runs/visdr/best.pt")
ap.add_argument("--mode", choices=["eval", "dagger"], default="eval")
ap.add_argument("--episodes", type=int, default=50)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--steps", type=int, default=1200, help="max control steps per episode (30 Hz)")
ap.add_argument("--place_x", type=float, nargs=2, default=[0.18, 0.68])
ap.add_argument("--place_y", type=float, nargs=2, default=[-0.36, 0.34])
ap.add_argument("--cube_yaw", type=float, default=45.0)
ap.add_argument("--init_frac", type=float, default=0.15, help="random start: +- this fraction of each joint range around HOME")
ap.add_argument("--init_clear", type=float, default=0.03,
                help="random start: every arm / hand geom at least this far from the table, cabinet and drawer [m]")
ap.add_argument("--succ_mm", type=float, default=10.0, help="success: cube centre within this of the tape centre [mm]")
ap.add_argument("--succ_yaw", type=float, default=10.0, help="success: cube yaw within this of the tape's (mod 90) [deg]")
ap.add_argument("--vis_gate", type=float, default=0.5)
ap.add_argument("--min_conf", type=float, default=0.3)
ap.add_argument("--jpeg", type=int, default=92)
ap.add_argument("--width", type=int, default=960)
ap.add_argument("--height", type=int, default=540)
ap.add_argument("--fovy", type=float, default=42.0)
ap.add_argument("--test_scene", action="store_true", help="nominal camera mounts, real arm colours")
ap.add_argument("--chunk_exec", type=int, default=1)
ap.add_argument("--no_ensemble", action="store_true")
ap.add_argument("--ens_m", type=float, default=0.1)
ap.add_argument("--smooth", type=float, default=0.5)
ap.add_argument("--accel_steps", type=int, default=8)
ap.add_argument("--oracle", action="store_true", help="diagnostic: TRUE object positions / yaw instead of the cameras")
ap.add_argument("--video", type=int, default=0, help="overview videos of the first N episodes")
ap.add_argument("--video_eps", type=int, nargs="*", default=None,
                help="overview videos of exactly these episode indices (runs every episode up to the last one; same tasks as the full run), e.g. --video_eps 0 1 5")
ap.add_argument("--video_view", type=float, nargs=3, default=[1.4, 180.0, -28.0], metavar=("DIST", "AZIM", "ELEV"),
                help="overview camera: distance [m], azimuth, elevation [deg] (default = eval_pp_vision --video_layout views overview; the drawer slide images: 1.475 -144 -25 with --video_lookat 0.30 0 0.095 --video_size 1080 720)")
ap.add_argument("--video_lookat", type=float, nargs=3, default=[0.44, 0.0, 0.20])
ap.add_argument("--video_size", type=int, nargs=2, default=[1280, 720], metavar=("W", "H"))
ap.add_argument("--video_layout", choices=["views", "overview"], default="views",
                help="views: 1920x720 = overview (with both cameras drawn) + camera A + camera B, as eval_pp_vision "
                     "--video_layout views (the overview alone is saved too); overview: the overview only")
ap.add_argument("--traj_dir", default="",
                help="save every episode's per-step trajectory (core target TCP, actual TCP, handle, cube, gripper, drawer opening, joints) as <traj_dir>/<tag>_ep###.npz -- for plotting (scripts plot_traj.py)")
ap.add_argument("--video_only", action="store_true",
                help="with --video_eps: simulate ONLY those episodes; the others just draw their task and start pose "
                     "(same random stream, so the recorded episodes are the same tasks as in the full run)")
ap.add_argument("--trace", type=int, default=0, help="print every 30th step of the first N episodes")
# DAgger
ap.add_argument("--out", default="expert_drawer_dag1", help="dagger: dataset name under fr3_pick_gen/datasets")
ap.add_argument("--dag_every", type=float, default=150.0, help="dagger: mean steps between random intervention onsets")
ap.add_argument("--dag_len", type=int, default=90, help="dagger: steps per intervention")
ap.add_argument("--dag_trigger", choices=["random", "place", "both"], default="random",
                help="dagger: random = random onsets + stalls; place = ONE intervention per episode when the cube is out "
                     "and carried to within --dag_place_r of the tape (the expert lowers, aligns, releases, retreats); "
                     "both = the two together (random onsets at the --dag_every rate)")
ap.add_argument("--dag_place_r", type=float, default=0.12, help="dagger place trigger: TCP - tape xy distance [m]")
ap.add_argument("--dag_place_len", type=int, default=150, help="dagger place trigger: steps of the intervention")
ap.add_argument("--stall_steps", type=int, default=45)
ap.add_argument("--stall_mm", type=float, default=5.0)
ap.add_argument("--gpu_mem_frac", type=float, default=0.3)
add_anchor_args(ap)
ap.set_defaults(anc_dist="3d", anc_r_in=0.04, anc_r_out=0.10,   # (if --anchor_mode auto: handle from the side)
                anchor_mode="off")   # default: the core's own output only; the anchor blend is an external rule
args, rest = ap.parse_known_args()
assert BS.TASK == "drawer", "run with TASK=drawer"
ROBOT = robot_entry(args.robot)
CONTROL = args.control if args.control != "auto" else ("ik" if ROBOT == "fr3" else "generic")
if ROBOT != "fr3" and args.mode != "eval":
    raise SystemExit("--robot <other arm>: --mode eval only (the expert and the DAgger data are the FR3's)")
if not args.ckpt and not args.replay:
    raise SystemExit("--ckpt is required (or --replay <dataset>)")
if ROBOT != "fr3":
    os.environ["NEW_ARM"] = ROBOT                       # build_scene_arm.py (physics and the render scenes)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEV.type == "cuda" and args.gpu_mem_frac < 1:
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)
D, HALF = BS.DRAWER, BS.OBJECT_HALF_SIZE
CONTROL_HZ, SIM_HZ = 30, 500
SUB = SIM_HZ // CONTROL_HZ
G_OPEN, G_CLOSED = 255.0, 0.0
VSTEP = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]) / CONTROL_HZ
OBJ_COL = {"cube": "object_xyz", "tape": "place_xyz", "handle": "handle_xyz"}


def _ancestors(m, b):
    out = []
    while b > 0:
        b = m.body_parentid[b]; out.append(b)
    return out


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


class _Shaper:
    """fallback for joint_tracker.CommandShaper (local tests): per-joint velocity / acceleration limit + smoothing"""

    def __init__(self, vstep, accel_steps, smooth):
        self.v, self.a, self.s = vstep, vstep / max(1, accel_steps), smooth
        self.dq = np.zeros_like(vstep)

    def __call__(self, q, q_goal):
        dq = np.clip(q_goal - q, -self.v, self.v)
        dq = np.clip(dq, self.dq - self.a, self.dq + self.a)
        self.dq = self.s * self.dq + (1 - self.s) * dq if self.s > 0 else dq
        return q + self.dq


try:
    from joint_tracker import CommandShaper as Shaper                                          # noqa: E402
except Exception:
    Shaper = _Shaper


def main():
    rng = np.random.default_rng(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    # ------------------------------------------------------------------ task model: the FR3 drawer scene
    # (task sampling, FR3-graspable cube poses, the FR3 start pose, the expert) -- also the physics for --robot fr3
    mt = BS.build_model(); dt = mujoco.MjData(mt); d_ik = mujoco.MjData(mt)
    mt.opt.timestep = 1.0 / SIM_HZ
    names = [f"fr3_joint{i}" for i in range(1, 8)]
    jid = [mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    qadr = np.array([mt.jnt_qposadr[j] for j in jid]); vadr = np.array([mt.jnt_dofadr[j] for j in jid])
    f_adr_all = [mt.jnt_qposadr[mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_JOINT, n)]
                 for n in ("hand_finger_joint1", "hand_finger_joint2")]
    lo, hi = mt.jnt_range[jid, 0], mt.jnt_range[jid, 1]
    site = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
    root = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_BODY, "fr3_link0")
    robot_b = {b for b in range(mt.nbody) if any(p == root for p in _ancestors(mt, b))} | {root}
    desk_bt = {mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("desk", "drawer")}
    d_chk = mujoco.MjData(mt)
    robot_geoms = [g for g in range(mt.ngeom) if mt.geom_bodyid[g] in robot_b and mt.geom_contype[g] | mt.geom_conaffinity[g]]
    obst_geoms = [g for g in range(mt.ngeom) if (mt.geom_bodyid[g] in desk_bt or
                  (mujoco.mj_id2name(mt, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("table"))
                  and mt.geom_contype[g] | mt.geom_conaffinity[g]]
    GP = GraspPlanner(mt, site, qadr, vadr, lo, hi, robot_b, desk_bt, f_adr_all,
                      shifts=[D["R"] @ np.array([0.012, 0.0, 0.0]), np.array([0.0, 0.0, 0.006])])
    E = DrawerExpert(D, HALF, CONTROL_HZ, GP)
    sl_adr_t = mt.jnt_qposadr[mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")]
    o_adr_t = mt.jnt_qposadr[mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")]

    # ------------------------------------------------------------------ physics of the run: this arm in the same scene
    if ROBOT == "fr3":
        m, d = mt, dt
    else:
        import build_scene_arm as BSA
        m = BSA.build_model(); d = mujoco.MjData(m); m.opt.timestep = 1.0 / SIM_HZ
    arm = SimArm(m, d, ROBOT, DEV, CONTROL_HZ, SIM_HZ, grip_open=args.grip_open)
    h_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "handle_site")
    sl_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")]
    o_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")]
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    b_el = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fr3_link4")
    b_wr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fr3_link6")
    tape_mid = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "place_target")]
    desk_b = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("desk", "drawer")}
    handle_g = {g for g in range(m.ngeom)
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("drawer_handle")}
    VST = arm.vstep
    lim_t = torch.tensor(arm.lim, dtype=torch.float32, device=DEV)

    gc, gc_geoms = None, []
    if CONTROL == "generic":
        torch.set_num_threads(args.gc_threads)
        from fk_encoder.fk_encoder import FKEncoder
        gc_geoms = BoxScene.mujoco_geoms(m, skip_bodies=arm.robot_b | {obj})
        if args.gc_scene != "full":
            gc_geoms = [g for g in gc_geoms if args.gc_scene == "table" and
                        (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("table")]
        enc_cpu = FKEncoder(arm.name, os.path.join(R, "configs", "robots.yaml"), project_root=R, device="cpu")
        gc = GenericControl(enc_cpu, arm.lim, arm.wrap, BoxScene(), c_post=args.c_post, sigma0=args.sigma0,
                            post_cmp=args.posture_cmp,
                            iters=args.gc_iters, r_link=0.06 if args.r_link in ("auto", "spheres") else float(args.r_link),
                            tcp_frac=args.tcp_frac)      # small problem: CPU
        if args.r_link == "auto":
            from ce.link_radius import ArmView, apply_auto
            apply_auto(m, ArmView(m, min(arm.robot_b), arm.qadr, arm.lim, arm.wrap, arm.grip_b), gc)
        if args.r_link == "spheres":                     # collision spheres per link, from the arm model
            from ce.link_radius import ArmView, apply_spheres
            apply_spheres(m, ArmView(m, min(arm.robot_b), arm.qadr, arm.lim, arm.wrap, arm.grip_b), gc)
        if args.gc_scene == "base_plane":                 # z >= 0 in the base frame (the arm's mounting), no scene geoms
            from ce.control import base_plane_scene
            gc.scene = base_plane_scene(); gc_geoms = []
            gc.scene.update_from_mujoco = lambda *a_, **k_: None
        print(f"[control] generic: {len(gc_geoms)} obstacle boxes "
              f"{[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in gc_geoms]} | posture hint {args.posture}"
              + (f" (sigma {args.sigma_fixed})" if args.posture == "fixed" else "") + f" | scene model {args.gc_scene}")
    else:
        print(f"[control] tcp_ik ({ROBOT})")

    # start pose of another arm: EVERY arm / gripper geom >= --init_clear from the table / desk / drawer (as the FR3's
    # start_pose); pairs already that close at the arm's seed pose (its base on the table) are skipped
    arm_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm.robot_b and m.geom_contype[g] | m.geom_conaffinity[g]]
    obst_run = [g for g in range(m.ngeom) if (m.geom_bodyid[g] in desk_b or
                (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("table"))
                and m.geom_contype[g] | m.geom_conaffinity[g]]
    d_sc = mujoco.MjData(m)
    clear_pairs = [None]

    def start_clear(q, qpos_scene):
        if clear_pairs[0] is None:
            d_sc.qpos[:] = qpos_scene; d_sc.qpos[arm.qadr] = arm.seed
            mujoco.mj_kinematics(m, d_sc); mujoco.mj_comPos(m, d_sc)
            clear_pairs[0] = [(g1, g2) for g1 in arm_geoms for g2 in obst_run
                              if mujoco.mj_geomDistance(m, d_sc, g1, g2, args.init_clear, None) >= args.init_clear]
        d_sc.qpos[:] = qpos_scene; d_sc.qpos[arm.qadr] = q
        mujoco.mj_kinematics(m, d_sc); mujoco.mj_comPos(m, d_sc)
        return all(mujoco.mj_geomDistance(m, d_sc, g1, g2, args.init_clear, None) >= args.init_clear
                   for g1, g2 in clear_pairs[0])

    def start_arm(gs_, f0, ep, posture=None, salt=0):
        """collision-free start (links: the layer's clearance; whole arm + gripper: >= --init_clear) or None"""
        for k in range(6):
            q = gs_.start(f0[:3].cpu(), f0[3:9].cpu(), torch.tensor(arm.seed, dtype=torch.float32), posture=posture,
                          gen=torch.Generator().manual_seed(args.seed * 1000 + ep + salt + 101 * k))
            if q is not None and start_clear(q.cpu().numpy().astype(np.float64), d.qpos.copy()):
                return q
        return None

    link_geoms = [g for g in arm_geoms if m.geom_bodyid[g] not in arm.grip_b and
                  not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").startswith(
                      ("arm_grip", "hand"))]
    desk_geoms_run = [g for g in obst_run if m.geom_bodyid[g] in desk_b]
    d_cl = mujoco.MjData(m)

    def true_link_clear(cap=0.30):
        """measurement only: min distance [m] of the arm's LINK geoms (gripper excluded) to the desk / drawer, from
        the physics state -- what a scene-less control layer has to keep without knowing it"""
        d_cl.qpos[:] = d.qpos; mujoco.mj_kinematics(m, d_cl); mujoco.mj_comPos(m, d_cl)
        best = cap
        for g1 in link_geoms:
            for g2 in desk_geoms_run:
                best = min(best, mujoco.mj_geomDistance(m, d_cl, g1, g2, best, None))
        return best

    def hit_desk():
        for i in range(d.ncon):
            c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for rb, og, ob in ((b1, c.geom2, b2), (b2, c.geom1, b1)):
                if rb in arm.robot_b and ob in desk_b and c.dist < -0.001:
                    if og in handle_g and rb in arm.grip_b:
                        continue
                    return (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, rb),
                            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, og), -1000 * c.dist)
        return None

    # ------------------------------------------------------------------ task distribution (= expert data)
    cams_xyz = np.array([CAM_A, CAM_B], float)
    d_vis = mujoco.MjData(mt)
    desk_geoms = {g for g in range(mt.ngeom) if mt.geom_bodyid[g] in desk_bt}
    gid = np.zeros(1, np.int32)

    def seen(p, opening, cam):
        d_vis.qpos[:] = 0; d_vis.qpos[sl_adr_t] = -opening
        mujoco.mj_kinematics(mt, d_vis)
        v = p - cam; dist = float(np.linalg.norm(v))
        for _ in range(4):
            r = mujoco.mj_ray(mt, d_vis, cam, v / dist, None, 1, -1, gid)
            if r < 0 or r > dist - 0.01:
                return True
            if int(gid[0]) in desk_geoms:
                return False
            cam = cam + v / dist * (r + 0.002); v = p - cam; dist = float(np.linalg.norm(v))
        return True

    def tape_seen(place):
        pts = [place + [dx, dy, 0.001] for dx, dy in ((0, 0), (0.03, 0.03), (0.03, -0.03), (-0.03, 0.03), (-0.03, -0.03))]
        return all(seen(pt, op, c) for c in cams_xyz for op in (0.0, D["open"]) for pt in pts)

    def sample_task():
        for _ in range(200):
            ix0, ix1 = D["in_x"]
            cube_l = np.array([rng.uniform(ix0 + HALF + 0.01, ix1 - HALF - 0.01),
                               rng.uniform(-D["in_y"] + HALF + 0.01, D["in_y"] - HALF - 0.01), D["bottom_z"] + HALF])
            cube = BS.drawer_to_world(cube_l)
            for _ in range(500):
                place = np.array([rng.uniform(*args.place_x), rng.uniform(*args.place_y), 0.0])
                pl = BS.drawer_from_world(place)
                if not (-D["open"] - 0.08 < pl[0] < D["board_x1"] + 0.05 and abs(pl[1]) < D["board_y"] + 0.06) \
                        and np.linalg.norm(place[:2] - cube[:2]) > 0.12 and tape_seen(place):
                    break
            else:
                continue
            cyaw = np.radians(rng.uniform(-args.cube_yaw, args.cube_yaw))
            qw = np.zeros(mt.nq); qw[:] = mt.qpos0; qw[sl_adr_t] = -D["open"]
            qw[o_adr_t:o_adr_t + 3] = BS.drawer_to_world(cube_l - [D["open"], 0, 0])
            qw[o_adr_t + 3:o_adr_t + 7] = [np.cos(cyaw / 2), 0, 0, np.sin(cyaw / 2)]
            Rc0 = np.array([[np.cos(cyaw), -np.sin(cyaw), 0], [np.sin(cyaw), np.cos(cyaw), 0], [0, 0, 1]])
            if not any(seen(qw[o_adr_t:o_adr_t + 3] + [0, 0, HALF], D["open"], c) for c in cams_xyz):
                continue
            if GP.plan(qw, qw[o_adr_t:o_adr_t + 3].copy(), Rc0) is None:
                continue
            return cube, cyaw, place
        raise RuntimeError("no task sample")

    # ------------------------------------------------------------------ --replay: FR3 expert episodes (no core)
    from fk_encoder.fk_encoder import FKEncoder
    fk = FKEncoder("fr3", os.path.join(R, "configs", "robots.yaml"), project_root=R, device=DEV)   # FR3 start TCP / replay
    rep_eps = []
    if args.replay:
        rdir = Path(R) / "fr3_pick_gen" / "datasets" / args.replay / "data" / "chunk-000"
        rep_eps = sorted(rdir.glob("episode_*.parquet"))
        if not rep_eps:
            raise SystemExit(f"--replay: no episodes in {rdir}")
        print(f"[replay] {len(rep_eps)} FR3 expert episodes of {args.replay}: the arm follows their TCP path, gripper "
              f"and posture (sigma {args.replay_sigma}) -- no core, no cameras")

    # ------------------------------------------------------------------ cameras (render-only scenes)
    use_cams = not (args.oracle or args.replay)
    scenes = []
    W, H = args.width, args.height
    if use_cams:
        common = ["--ee_site", "tcp_site", "--cube", "object", "--table_geom", "table_top", "--n_occ", "0",
                  "--p_distractor", "0", "--handle", "drawer_handle"]
        if not any(r_.startswith("--pick_gen") for r_ in rest):
            common += ["--pick_gen", os.path.join(R, "fr3_pick_gen", "scripts"), "--scene_module", "build_scene"]
        common += scene_flags(ROBOT)                     # (other arm: build_scene_arm, its joints, its TCP site)
        gs = [G.parse_args(rest + common + cam_args(k, args.width, args.height, args.fovy)) for k in range(2)]
        scenes = [G.Scene(g) for g in gs]
        table_z = scenes[0].a.table_z or 0.0
        # render scene joints <- physics joints, by name (arm, gripper, cube, drawer)
        J = mujoco.mjtObj.mjOBJ_JOINT
        for sc in scenes:
            sc.qmap = []
            for j in range(sc.m.njnt):
                jp = mujoco.mj_name2id(m, J, mujoco.mj_id2name(sc.m, J, j) or "")
                if jp >= 0 and (jp in [mujoco.mj_name2id(m, J, n) for n in arm.joint_names] or
                                m.jnt_bodyid[jp] in arm.robot_b):
                    sc.qmap.append((sc.m.jnt_qposadr[j], m.jnt_qposadr[jp]))
            sc.qmap = np.array(sc.qmap, int).reshape(-1, 2)
    else:
        table_z = 0.0
    enc_ck = None
    ENC_OBJS = ["cube", "tape", "handle"]
    if use_cams:
        enc_ck = torch.load(os.path.join(R, args.encoder) if not os.path.isabs(args.encoder) else args.encoder,
                            map_location="cpu", weights_only=False)
        ENC_OBJS = list(enc_ck.get("objs", ("cube", "tape"))); del enc_ck
        from object_latent import load_any_encoder
        from kp_conf import heatmap_conf
        enc, in_hw, _ = load_any_encoder(os.path.join(R, args.encoder) if not os.path.isabs(args.encoder) else args.encoder, DEV)
    PERC = None
    if args.perception == "taskfree" and use_cams:
        from ce.perception import Perception
        from ce.datatypes import Detections
        PERC = Perception(ENC_OBJS, 2, args.min_conf, yaw_slot="cube", filt=args.perc_filt,
                          attach=args.perc_attach)
        print(f"[perception] task-free ce.Perception over {ENC_OBJS} (no planes, no in-hand rule)")
    hx_loc = float(D["handle"][0])
    floor_z = float(D["origin"][2] + D["bottom_z"]) + HALF
    to_loc = lambda p: D["R"].T @ (np.asarray(p, float) - D["origin"])

    def sync_render(cam_state):
        for k, sc in enumerate(scenes):
            sm, sd = sc.m, sc.d
            if ROBOT == "fr3":
                sd.qpos[sc.arm_q] = d.qpos[arm.qadr]
                for j in sc.finger_j:
                    sd.qpos[sm.jnt_qposadr[j]] = d.qpos[arm.f_adr]
            else:
                sd.qpos[sc.qmap[:, 0]] = d.qpos[sc.qmap[:, 1]]
            sd.qpos[sc.cube.qadr:sc.cube.qadr + 7] = d.qpos[o_adr:o_adr + 7]
            sd.qpos[sc.slide_adr] = d.qpos[sl_adr]
            mujoco.mj_forward(sm, sd)

    perc_rows = []
    gid1 = np.zeros(1, np.int32)
    obj_geoms = {"cube": {g for g in range(m.ngeom) if m.geom_bodyid[g] == obj}, "handle": set(handle_g)}
    tape_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "place_target")
    obj_geoms["tape"] = {g for g in range(m.ngeom) if m.geom_bodyid[g] == tape_b}

    def geo_visible(o, p, cam):
        """is the object point p seen from cam (first geom on the ray = the object's own, or nothing before it)"""
        v = np.asarray(p, float) - cam; dist = float(np.linalg.norm(v))
        r = mujoco.mj_ray(m, d, cam, v / dist, None, 1, -1, gid1)
        return r < 0 or r > dist - 0.012 or int(gid1[0]) in obj_geoms.get(o, ())

    @torch.no_grad()
    def perceive():                                  # (encoder / heatmap_conf: loaded above when cameras are used)
        imgs, cams = [], []
        for sc in scenes:
            sc.r_rgb.update_scene(sc.d, camera=sc.cam, scene_option=sc.opt)
            imgs.append(jpeg(sc.r_rgb.render(), args.jpeg))
            cams.append((G.intrinsics(W, H, sc.m.cam_fovy[sc.cam]), sc.d.cam_xpos[sc.cam].copy(), sc.d.cam_xmat[sc.cam].copy()))
        x = torch.from_numpy(np.stack(imgs)).to(DEV).permute(0, 3, 1, 2).float() / 255.0
        if tuple(x.shape[-2:]) != tuple(in_hw):
            x = F.interpolate(x, size=tuple(in_hw), mode="bilinear", align_corners=False)
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            o = enc(x)
        uv = (o["uv"].float() / torch.tensor([in_hw[1], in_hw[0]], device=DEV)).cpu().numpy() * [W, H]
        conf = heatmap_conf(o["prob"]).cpu().numpy()
        if "vis_logit" in o and args.vis_gate > 0:
            conf = np.where(torch.sigmoid(o["vis_logit"].float()).cpu().numpy() >= args.vis_gate, conf, 0.0)
        yv = o["yaw"].float().cpu().numpy() if "yaw" in o else None
        return uv, conf, yv, cams

    # ------------------------------------------------------------------ decision core
    if args.replay:
        core, cfg, OBJS, N, NE, T, K, nf, use_tcp = None, {}, ["handle", "cube", "tape"], 3, 0, 1, 1, 6, False
        has_post = False
    else:
        core, cfg = load_vision_core(args.ckpt if os.path.isabs(args.ckpt) else os.path.join(R, args.ckpt), DEV)
        OBJS = list(cfg.get("objs") or [])
        if not OBJS or cfg.get("space") != "tcp":
            raise SystemExit("eval_drawer needs an object-set task-space core (--objs handle,cube,tape --space tcp)")
        missing = [o for o in OBJS if o not in ENC_OBJS]
        if missing:
            raise SystemExit(f"core objects {missing} not in the encoder's {ENC_OBJS}")
        N, NE = len(OBJS), int(cfg.get("n_extra", 0))
        T, K, nf = int(cfg["t_history"]), int(cfg["chunk"]), int(cfg["n_freq"])
        use_tcp = bool(cfg.get("use_tcp", False))
        has_post = bool(core.posture_head)
    if CONTROL == "generic" and args.posture != "none" and not args.replay and not has_post:
        print("[control] WARNING: the core has no posture head -> --posture none")
        args.posture = "none"
    runner = ChunkRunner(K, args.chunk_exec, not args.no_ensemble, args.ens_m)
    blend = AnchorBlend(core, args) if core is not None else None
    print(f"[core] {args.ckpt or '(replay)'}  objects {OBJS}  T={T} K={K}  extra {NE}  anchor "
          f"{'on' if blend is not None and blend.on else 'off'}  posture head {'yes' if has_post else 'no'} | robot "
          f"{ROBOT} control {CONTROL} | encoder {args.encoder if use_cams else '-'} {ENC_OBJS} | mode {args.mode}")
    from decision_core.vision_core import REL_M

    if args.mode == "dagger":
        OUT = Path(R) / "fr3_pick_gen" / "datasets" / args.out / "data" / "chunk-000"
        OUT.mkdir(parents=True, exist_ok=True)
        exp_frames = {}
        n_prev = len(list(OUT.glob("episode_*.parquet")))
        if n_prev:
            raise SystemExit(f"{OUT} already has {n_prev} episodes -- use a new --out")
    renderer = None
    vid_eps = set(args.video_eps) if args.video_eps else set(range(args.video))
    if args.video_eps and args.episodes <= max(vid_eps):
        args.episodes = max(vid_eps) + 1                 # run every episode up to the last one asked for
    if vid_eps:
        import imageio
        vdir = Path(R) / "logs" / "drawer_videos"; vdir.mkdir(parents=True, exist_ok=True)
        vw, vh = args.video_size
        m.vis.global_.offwidth, m.vis.global_.offheight = max(vw, m.vis.global_.offwidth), max(vh, m.vis.global_.offheight)
        renderer = mujoco.Renderer(m, vh, vw)
        vcam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(m, vcam)
        vcam.distance, vcam.azimuth, vcam.elevation = args.video_view
        vcam.lookat = np.array(args.video_lookat)
        ov_opt = mujoco.MjvOption(); ov_opt.sitegroup[:] = 0                 # no site markers in the video
    vstore = {"overview": [], "cameraA": [], "cameraB": []}

    def video_frame():
        """overview (+ both perception cameras as RealSense-like models) and, for --video_layout views, the two
        camera images the encoder sees (state synced first)"""
        renderer.update_scene(d, camera=vcam, scene_option=ov_opt)
        scn = renderer.scene
        cam_list = scenes[:2] if scenes else []
        if cam_list:
            sync_render(None)

        def add(gtype, size, pos, mat, rgba):
            if scn.ngeom < scn.maxgeom:
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype, np.asarray(size, np.float64), np.asarray(pos, np.float64),
                                    np.asarray(mat, np.float64).flatten(), np.asarray(rgba, np.float32))
                scn.ngeom += 1
        for sc_, tagc in zip(cam_list, ([1.0, 0.8, 0.1, 1.0], [0.1, 0.8, 1.0, 1.0])):
            pos = np.asarray(sc_.d.cam_xpos[sc_.cam], np.float64); Rm = np.asarray(sc_.d.cam_xmat[sc_.cam], np.float64).reshape(3, 3)
            add(mujoco.mjtGeom.mjGEOM_BOX, [0.045, 0.0125, 0.0125], pos, Rm, [0.18, 0.18, 0.2, 1.0])
            for dx in (-0.028, 0.0, 0.028):
                add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0065, 0.002, 0.0], pos + Rm @ np.array([dx, 0.0, -0.0125]), Rm,
                    [0.05, 0.05, 0.07, 1.0])
            add(mujoco.mjtGeom.mjGEOM_BOX, [0.03, 0.004, 0.004], pos + Rm @ np.array([0.0, 0.0165, 0.0]), Rm, tagc)
        vstore["overview"].append(renderer.render().copy())
        if args.video_layout == "views" and cam_list:
            for key, sc_ in zip("AB", cam_list):
                o_ = mujoco.MjvOption(); o_.geomgroup[:] = sc_.opt.geomgroup; o_.flags[:] = sc_.opt.flags; o_.sitegroup[:] = 0
                sc_.r_rgb.update_scene(sc_.d, camera=sc_.cam, scene_option=o_)
                vstore["camera" + key].append(sc_.r_rgb.render().copy())

    def video_save(ep, ok):
        from PIL import Image, ImageDraw
        base = vdir / f"{tag}_{args.mode}_ep{ep:03d}_{'ok' if ok else 'fail'}"
        imageio.mimsave(f"{base}.mp4", vstore["overview"], fps=CONTROL_HZ // 2, quality=8); print(f"    [video] {base}.mp4")
        if vstore["cameraA"]:
            ow, oh = args.video_size; sw, sh_ = ow // 2, oh // 2
            comp = []
            for a_, b_, c_ in zip(vstore["overview"], vstore["cameraA"], vstore["cameraB"]):
                cv = Image.new("RGB", (ow + sw, oh), (255, 255, 255))
                cv.paste(Image.fromarray(a_), (0, 0))
                cv.paste(Image.fromarray(b_).resize((sw, sh_), Image.BILINEAR), (ow, 0))
                cv.paste(Image.fromarray(c_).resize((sw, sh_), Image.BILINEAR), (ow, sh_))
                dr = ImageDraw.Draw(cv)
                for (x_, y_, t_, col) in ((8, 8, "overview", (255, 255, 255)), (ow + 8, 8, "camera A", (255, 204, 26)),
                                          (ow + 8, sh_ + 8, "camera B", (26, 204, 255))):
                    dr.rectangle([x_ - 4, y_ - 4, x_ + 8 * len(t_) + 4, y_ + 14], fill=(0, 0, 0)); dr.text((x_, y_), t_, fill=col)
                comp.append(np.asarray(cv))
            imageio.mimsave(f"{base}_composite.mp4", comp, fps=CONTROL_HZ // 2, quality=8)
            print(f"    [video] {base}_composite.mp4")
        for k_ in vstore:
            vstore[k_] = []
    tag = Path(args.ckpt).stem if args.ckpt else f"replay_{args.replay}"
    if ROBOT != "fr3":
        tag += f"_{ROBOT}"

    res, kept, n_frames, t0 = [], 0, 0, time.time()
    gstats = []                                         # generic control: per-step diagnostics
    track = []                                          # |actual TCP after the step - TCP the core asked for|
    link_cl = []                                        # (true link clearance to desk/drawer, hint sigma)
    for ep in range(args.episodes):
        rep = None
        if args.replay:                                  # the expert episode's task and path
            dfr = pd.read_parquet(rep_eps[(args.replay_start + ep) % len(rep_eps)])
            st = np.stack(dfr["observation.state"].to_numpy())[:, :7]
            ac = np.stack(dfr["action"].to_numpy())[:, :7]
            with torch.no_grad():
                fa = fk.forward(torch.tensor(ac, dtype=torch.float32, device=DEV))
            rep = dict(p=fa[:, :3], r6=fa[:, 3:9], kv=fa[:, 9:15], g=dfr["gripper_closed"].to_numpy() > 0.5, i=0, wait=0)
            cube = np.asarray(dfr["object_xyz"].iloc[0], float)
            qo = np.asarray(dfr["object_quat"].iloc[0], float)
            cyaw = 2 * np.arctan2(qo[3], qo[0]); place = np.asarray(dfr["place_xyz"].iloc[0], float)
            q0f = st[0]
        else:
            cube, cyaw, place = sample_task()
            # FR3 start pose on the task model (same sampler / random stream as before for every arm)
            mujoco.mj_resetData(mt, dt)
            dt.qpos[o_adr_t:o_adr_t + 3] = cube; dt.qpos[o_adr_t + 3:o_adr_t + 7] = [np.cos(cyaw / 2), 0, 0, np.sin(cyaw / 2)]
            q0f = start_pose(mt, d_chk, dt.qpos.copy(), qadr, lo, hi, rng, args.init_frac, robot_geoms, obst_geoms,
                             args.init_clear)
            if q0f is None:
                raise RuntimeError(f"no collision-free start within --init_frac {args.init_frac}")
        if args.video_only and ep not in vid_eps:        # task + start drawn (random stream kept), not simulated
            continue
        mujoco.mj_resetData(m, d)
        d.qpos[o_adr:o_adr + 3] = cube; d.qpos[o_adr + 3:o_adr + 7] = [np.cos(cyaw / 2), 0, 0, np.sin(cyaw / 2)]
        if ROBOT == "fr3":
            q0 = q0f
        else:                                            # this arm: collision-free pose with the FR3 start TCP
            with torch.no_grad():
                f0 = fk.forward(torch.tensor(np.asarray(q0f, np.float32)[None], device=DEV))[0]
            mujoco.mj_forward(m, d)
            if gc is None and not hasattr(arm, "enc_cpu"):
                from fk_encoder.fk_encoder import FKEncoder
                arm.enc_cpu = FKEncoder(arm.name, os.path.join(R, "configs", "robots.yaml"), project_root=R, device="cpu")
            gs_ = gc if gc is not None else GenericControl(arm.enc_cpu, arm.lim, arm.wrap, BoxScene(), tcp_frac=args.tcp_frac)
            if gc is None:
                gs_geoms = BoxScene.mujoco_geoms(m, skip_bodies=arm.robot_b | {obj})
            gs_.scene.update_from_mujoco(m, d, gc_geoms if gc is not None else gs_geoms)
            qs = start_arm(gs_, f0, ep)
            if qs is None:
                res.append(dict(placed=False, strict=False, ok=False, opened=False, out=False, err=float("nan"),
                                yaw=float("nan"), cause="no start pose", steps=0, n_int=0))
                print(f"  ep{ep:3d}: fail    no collision-free start pose of {ROBOT} for the FR3 start TCP "
                      f"{np.round(f0[:3].cpu().numpy(), 3)} ({gs_.last.get('pos_mm', float('nan')):.1f} mm, clearance "
                      f"{gs_.last.get('clear_mm', float('nan')):.0f} mm)", flush=True)
                continue
            q0 = qs.cpu().numpy().astype(np.float64)
        arm.set_q(q0)
        if ROBOT == "fr3":
            d.ctrl[arm.arm_acts] = q0
        arm.set_grip(False)
        mujoco.mj_forward(m, d)
        for _ in range(100):
            mujoco.mj_step(m, d)
        arm.set_q(q0)                                # the settle steps run without gravity compensation:
        mujoco.mj_forward(m, d)                      # put the arm back at its checked start pose
        d.mocap_pos[tape_mid] = place + [0, 0, 0.0004]
        mujoco.mj_forward(m, d)
        # cameras: same world for both, own mount jitter, appearance per episode (training distribution)
        for k, sc in enumerate(scenes):
            sm, sd = sc.m, sc.d
            sd.qpos[:] = sc.qpos_init
            sc.randomize_appearance(np.random.default_rng([args.seed, ep]), np.random.default_rng([args.seed, ep, 1000]))
            if args.test_scene:
                sm.geom_rgba[sc.robot_geoms] = sc.robot_rgba0
                sm.cam_pos[sc.cam] = sc.cam_pos0; sm.cam_quat[sc.cam] = sc.cam_quat0
            else:
                rj = np.random.default_rng([args.seed, ep, 3000 + k])
                sm.cam_pos[sc.cam] = sc.cam_pos0 + rj.normal(0, sc.a.cam_pos_std, 3)
                sm.cam_quat[sc.cam] = G.quat_mul(sc.cam_quat0, G.small_rot_quat(rj, np.deg2rad(sc.a.cam_rot_std)))
            sc.tape.set_pose(sm, sd, place[0], place[1], 0.0)
        if scenes:
            scenes[1].m.geom_rgba[scenes[1].robot_geoms] = scenes[0].m.geom_rgba[scenes[0].robot_geoms]

        # perception state (object permanence, as vision_dataset / render_encode_2cam)
        pos = {o: None for o in OBJS}; yaw_last = [None]; op_est = [0.0]
        if PERC is not None:
            PERC.reset()
        att = {"closed": False, "off": {}, "n": 0}               # objects held in the closed gripper (--attach)

        def observe(closed, tcp):
            """-> object tokens (N, tok) for the core and the observed positions {name: xyz or None}"""
            if args.replay:
                return None, {}
            if args.oracle:
                true = {"cube": d.xpos[obj].copy(), "tape": place.copy(), "handle": d.site_xpos[h_site].copy()}
                xyz = {o: true[o] for o in OBJS}; nv = {o: 2 for o in OBJS}
                Rc = d.xmat[obj].reshape(3, 3); yaw_obs = (float(np.arctan2(Rc[1, 0], Rc[0, 0])), 1)
            else:
                sync_render(None)
                uv, conf, yv, cams = perceive()
                xyz, nv = {}, {}
                if PERC is not None:                          # task-free perception (ce.Perception)
                    po = PERC(Detections(uv, conf, yv), cams, closed=bool(closed), tcp=tcp)
                    for o in OBJS:
                        k = ENC_OBJS.index(o)
                        fresh = po.mode[k] in ("triangulated", "prior")
                        xyz[o] = po.xyz[k] if (fresh or po.mode[k] == "attached") else None
                        nv[o] = int(round(po.vis[k] * 2)) if fresh else 0      # attached: position, visibility 0
                    yaw_obs = (np.nan, 0)
                    if "cube" in ENC_OBJS and po.extra.shape[1] >= 3:
                        ex = po.extra[ENC_OBJS.index("cube")]
                        if ex[2] > 0:
                            yaw_obs = (float(np.arctan2(ex[1], ex[0]) / 4), 1)
                for o in ([] if PERC is not None else OBJS):
                    k = ENC_OBJS.index(o); u2, c2 = uv[:, k], conf[:, k]
                    pr = None; plane = None
                    if o == "cube":
                        last = pos["cube"]
                        in_hand = closed and last is not None and np.linalg.norm(last - tcp) < 0.04
                        if in_hand:
                            pr = last
                        else:
                            plane = table_z + HALF
                            v = int(np.argmax(c2)); ro, rd = ray(u2[v], *cams[v])
                            if abs(rd[2]) > 1e-6:
                                pf = ro + (floor_z - ro[2]) / rd[2] * rd; lf = to_loc(pf)
                                if (D["in_x"][0] - op_est[0] - 0.01 <= lf[0] <= D["in_x"][1] - op_est[0] + 0.01
                                        and abs(lf[1]) <= D["in_y"] + 0.01):
                                    plane = floor_z
                    elif o == "tape":
                        plane = table_z
                    else:
                        plane = float(BS.drawer_to_world(D["handle"])[2]); pr = pos["handle"]
                    q_, info = triangulate(u2, c2, cams, plane_z=plane, min_w=args.min_conf, prior=pr)
                    xyz[o] = q_; nv[o] = len(info["views"]) if q_ is not None else 0
                if PERC is None:
                    yaw_obs = (np.nan, 0)
                if PERC is None and yv is not None and "cube" in ENC_OBJS:
                    kc = ENC_OBJS.index("cube"); w = np.where(conf[:, kc] >= args.min_conf, conf[:, kc], 0.0)
                    if w.sum() > 0:
                        vv = (w[:, None] * yv[:, kc]).sum(0) / w.sum()
                        yaw_obs = (float(np.arctan2(vv[1], vv[0]) / 4), int(np.linalg.norm(vv) > 0.7))
                if args.perc_diag:
                    true = {"cube": d.xpos[obj].copy(), "tape": place.copy(), "handle": d.site_xpos[h_site].copy()}
                    for o in OBJS:
                        k = ENC_OBJS.index(o)
                        geo = [geo_visible(o, true[o], cams[c][1]) for c in range(len(cams))]
                        e = (float(np.linalg.norm(xyz[o] - true[o])) if xyz[o] is not None and np.all(np.isfinite(xyz[o]))
                             else np.nan)
                        perc_rows.append((ep, o, int(closed), int(sum(geo)), int(nv[o]), e,
                                          float(conf[0, k]), float(conf[1, k])))
                if args.attach:
                    # a held object moves with the hand: at closing, remember the offset of every object within
                    # --attach_r of the TCP; while closed, if it is not seen at all (occluded by the gripper), it is
                    # at TCP + offset
                    if closed and not att["closed"]:
                        att["off"] = {o: pos[o] - tcp for o in OBJS
                                      if pos[o] is not None and np.linalg.norm(pos[o] - tcp) < args.attach_r}
                    if not closed:
                        att["off"] = {}
                    att["closed"] = closed
                    for o, off in att["off"].items():
                        pr_ = tcp + off
                        if xyz[o] is None or not np.all(np.isfinite(xyz[o])):
                            xyz[o] = pr_; nv[o] = 2; att["n"] += 1
            vis = np.zeros(N, np.float32); P_ = np.zeros((N, 3), np.float32)
            for i, o in enumerate(OBJS):
                if xyz[o] is not None and np.all(np.isfinite(xyz[o])):
                    pos[o] = np.asarray(xyz[o], float); vis[i] = nv[o] / 2.0
                P_[i] = pos[o] if pos[o] is not None else XYZ_C
            if pos.get("handle") is not None:
                op_est[0] = float(np.clip(hx_loc - to_loc(pos["handle"])[0], 0.0, D["travel"]))
            if yaw_obs[1] and np.isfinite(yaw_obs[0]):
                yaw_last[0] = yaw_obs[0]
            tok = xyz_tokens(torch.tensor(P_, device=DEV), torch.tensor(vis, device=DEV), nf)
            if NE:
                ex = torch.zeros(N, NE, device=DEV)
                if "cube" in OBJS and yaw_last[0] is not None and NE >= 3:
                    c = OBJS.index("cube"); ps = 4 * yaw_last[0]
                    ex[c, 0], ex[c, 1], ex[c, 2] = np.cos(ps), np.sin(ps), float(yaw_obs[1])
                tok = torch.cat([tok, ex], -1)
            return tok, {o: (pos[o].copy() if pos[o] is not None else None) for o in OBJS}

        # histories (the core reads THIS arm's TCP pose and its Franka-equivalent finger value)
        qt = arm.qt()
        z0 = arm.feat(qt)[0, :9]
        pn = lambda: torch.cat([torch.randn(3, device=DEV) * 0.001, torch.zeros(6, device=DEV)])
        zh = [z0 + pn() for _ in range(T - 1)] + [z0.clone()]
        fh = [arm.finger()] * T
        tok0, obs = observe(False, arm.tcp()[0])
        oh = [tok0.clone() for _ in range(T)] if tok0 is not None else None
        tcp_tok = lambda q: tcp_tokens(arm.enc, q, None, None, None, nf, coord="xyz")[0]
        th = [tcp_tok(qt) for _ in range(T)] if use_tcp else None
        if ROBOT != "fr3" and gc is not None and args.start_hint and (args.posture != "none" or args.start_src == "fr3"):
            # start BRANCH from the posture hint: a 6-dof arm cannot change branch (elbow up / down) continuously, so
            # the hint has to choose it here. Same start TCP -> the core's inputs do not depend on the branch.
            if args.start_src == "fr3":                      # no posture head: the FR3 start posture of this episode
                hint = GenericControl.posture_target(f0[9:15].cpu(), torch.full((2,), 0.003))
            elif args.replay:
                hint = GenericControl.posture_target(rep["kv"][0].cpu(), torch.full((2,), args.replay_sigma))
            else:
                with torch.no_grad():
                    core(torch.stack(zh)[None], torch.tensor([fh], dtype=torch.float32, device=DEV),
                         torch.stack(oh)[None], None, torch.stack(th)[None] if use_tcp else None)
                    kv, lv = core.last_post
                sg = torch.exp(0.5 * lv[0, 0].clamp(-8, 8)) * REL_M
                if args.posture == "fixed":
                    sg = torch.full_like(sg, args.sigma_fixed)
                hint = GenericControl.posture_target(kv[0, 0].cpu(), sg.cpu())
            uE0 = gc.kin(torch.tensor(q0, dtype=torch.float32)[None])[2][0]
            a0 = float(torch.rad2deg(torch.arccos((uE0 @ hint["uE"]).clamp(-1, 1))))
            gc.scene.update_from_mujoco(m, d, gc_geoms)
            qh = start_arm(gc, f0, ep, posture=hint, salt=7)
            if qh is not None:
                q0 = qh.cpu().numpy().astype(np.float64)
                arm.set_q(q0); mujoco.mj_forward(m, d)
                tok0, obs = observe(False, arm.tcp()[0])           # the image changed with the arm
                if oh is not None:
                    oh = [tok0.clone() for _ in range(T)]
            if args.trace > ep:
                print(f"    [start] elbow vs posture hint: {a0:.0f} deg -> {gc.last.get('elbow_deg', float('nan')):.0f} deg "
                      f"(hint sigma {hint['sE']:.3f} rad){'' if qh is not None else ' (no start with the hint, kept)'}",
                      flush=True)
        runner.reset(); shaper = Shaper(VST, args.accel_steps, args.smooth)
        anc = [None]; post = [None]
        closed, f_prev, lifting = False, arm.finger(), False
        ev = dict(opened=False, out=False, hit=None, hit_info="", why=None, t_open=None, t_grasp=None, sel=[], n_int=0)
        rows, frames, intervals = [], [], []
        rand_on = args.mode == "dagger" and args.dag_trigger in ("random", "both")
        expert_until, next_onset = -1, (int(rng.exponential(args.dag_every)) if rand_on else 10 ** 9)
        place_done = False
        q_cmd = arm.q(); tcp_hist = []; n_placed = 0
        tgt_prev = None                                       # the TCP the core asked for at the previous step
        trj = {k_: [] for k_ in ("t", "target", "tcp", "handle", "cube", "closed", "opening", "q")}
        for t in range(args.steps):
            p, Rm = arm.tcp()
            f = arm.finger(); moving = abs(f - f_prev) > 4e-4
            cube_now = d.xpos[obj].copy(); opening = -float(d.qpos[sl_adr])
            tcp_hist.append(p)
            # ---------------- who drives
            expert_on = t < expert_until
            if args.mode == "dagger" and not expert_on:
                stall = (len(tcp_hist) > args.stall_steps and
                         np.linalg.norm(tcp_hist[-1] - tcp_hist[-1 - args.stall_steps]) < args.stall_mm / 1000 and
                         not (closed and opening < D["open"] - 0.02))          # pulling slowly is not a stall
                near_place = (args.dag_trigger in ("place", "both") and not place_done and closed and ev["out"]
                              and np.linalg.norm(p[:2] - place[:2]) < args.dag_place_r)
                if near_place:
                    place_done = True
                if near_place or (rand_on and (t >= next_onset or (stall and t > 30))):
                    expert_until = t + (args.dag_place_len if near_place else args.dag_len); expert_on = True
                    intervals.append([t, None]); ev["n_int"] += 1
                    q_cmd = arm.q(); shaper = Shaper(VST, args.accel_steps, args.smooth)
            if expert_on:                                # (FR3 only: --mode dagger)
                s = dict(p=p, R=Rm, closed=closed, settled=(not moving) and f < 0.037,
                         opened=(not moving) and f > 0.038, cube=cube_now, cube_R=d.xmat[obj].reshape(3, 3).copy(),
                         place=place, handle=d.site_xpos[h_site].copy(), open=opening, lifting=lifting,
                         qpos=d.qpos.copy())
                r = E.rule(s)
                if r is None:
                    ev["why"] = "expert gave up (tipped / no grasp)"
                    if intervals and intervals[-1][1] is None:
                        intervals[-1][1] = t
                    break
                tgt, Rt, g_new, wait, ph, done, vmax = r
                lifting = PH[ph] in ("lift", "out") and closed
                if PH[ph] in ("handle", "pull", "release", "leave"):
                    E.grasp = None
                if not wait and g_new == closed:
                    p_n = E.move(p, tgt, vmax); R_n = turn(Rm, Rt, E.max_rot)
                    ref = E.grasp[3] if (E.grasp is not None and PH[ph] in ("approach", "descend", "close", "lift", "out")) \
                        else HOME_Q
                    d_ik.qpos[:] = d.qpos
                    q_new, err, _ = ik(m, d_ik, site, qadr, vadr, p_n, R_n, q_cmd, lo, hi, ref, iters=60)
                    if err <= 0.004:
                        q_cmd = q_new
                closed = g_new
                q_c = q_cmd
                if t + 1 >= expert_until:
                    intervals[-1][1] = t + 1
                    next_onset = (t + 1 + max(30, int(rng.exponential(args.dag_every)))) if rand_on else 10 ** 9
                    tcp_hist = []
                    runner.reset()
            else:
                qt = arm.qt()
                if args.replay:
                    # ---------------- the FR3 expert's path (diagnostic): advance once this arm has caught up
                    i = rep["i"]
                    g_change = i < len(rep["g"]) - 1 and rep["g"][i + 1] != rep["g"][i]   # grasp / release: be there
                    tol, wmax = (0.002, 3 * args.replay_wait) if g_change else (args.replay_tol, args.replay_wait)
                    if (np.linalg.norm(p - rep["p"][i].cpu().numpy()) < tol or rep["wait"] >= wmax) \
                            and i < len(rep["g"]) - 1:
                        rep["i"] = i = i + 1; rep["wait"] = 0
                    else:
                        rep["wait"] += 1
                    f_goal = torch.cat([rep["p"][i], rep["r6"][i]])[None]
                    closed = bool(rep["g"][i])
                    post[0] = (None if args.posture in ("none", "start") else
                               GenericControl.posture_target(rep["kv"][i], torch.full((2,), args.replay_sigma)))
                    pos_t = f_goal[:, :3]
                else:
                    # ---------------- the core
                    hist = torch.stack(zh)[None]; f_hist = torch.tensor([fh], dtype=torch.float32, device=DEV)
                    obj_hist = torch.stack(oh)[None]
                    tch = torch.stack(th)[None] if use_tcp else None

                    def predict():
                        with torch.no_grad():
                            o_, l_ = core(hist, f_hist, obj_hist, None, tch)
                        anc[0] = core.last_anc[0].detach() if core.last_anc is not None else None
                        o_ = o_[0]
                        if has_post:                         # posture head -> ensembled with the chunk: [kv(6), sigma(2)]
                            kv, lv = core.last_post
                            o_ = torch.cat([o_, kv[0], torch.exp(0.5 * lv[0].clamp(-8, 8)) * REL_M], -1)
                        return o_, torch.sigmoid(l_[0])
                    out, p_c = runner(t, predict)
                    out = out.reshape(1, -1)
                    f_goal = out[:, :9]
                    pos_t = f_goal[:, :3]
                    if blend.on:
                        pos_t = blend(f_goal[0, :3], anc[0], p, None, None, closed, obs=obs)[None]
                        if blend.last_alpha > 0:
                            ev["sel"].append(blend.last_sel)
                    closed = bool(p_c.item() > 0.5)
                    post[0] = None
                    if has_post and args.posture not in ("none", "start"):
                        kv, sg = out[0, -8:-2], out[0, -2:]
                        if args.posture == "fixed":
                            sg = torch.full_like(sg, args.sigma_fixed)
                        post[0] = GenericControl.posture_target(kv.cpu(), sg.cpu())
                if CONTROL == "generic":
                    gc.scene.update_from_mujoco(m, d, gc_geoms)          # the drawer moves
                    q_goal = gc.solve(qt[0].cpu(), pos_t[0].cpu(), f_goal[0, 3:9].cpu(), post[0],
                                      dq_max=(torch.tensor(VST * args.gc_vlim, dtype=torch.float32)
                                              if args.gc_vlim > 0 else None))[None].to(DEV)
                    gstats.append((gc.last["pos_mm"], gc.last["clear_mm"], gc.last["elbow_deg"], gc.last["ms"],
                                   post[0]["sE"] if post[0] else float("nan")))
                else:
                    q_goal = torch.max(torch.min(tcp_ik(arm.enc, qt, pos_t, f_goal[:, 3:9]), lim_t[:, 1]), lim_t[:, 0])
                q_c = shaper(arm.q(), q_goal[0].cpu().numpy())
                q_cmd = q_c
            # ---------------- record (dagger) and act
            if args.mode == "dagger":
                rows.append({"observation.state": np.append(d.qpos[qadr], f).astype(np.float32),
                             "observation.velocity": np.append(d.qvel[vadr], 0.0).astype(np.float32),
                             "action": np.append(q_c, G_CLOSED if closed else G_OPEN).astype(np.float32),
                             "gripper_closed": float(closed), "object_xyz": cube_now.astype(np.float32),
                             "object_quat": d.xquat[obj].astype(np.float32).copy(), "goal_xyz": cube.astype(np.float32),
                             "place_xyz": place.astype(np.float32), "phase": -1, "phase_name": "expert" if expert_on else "core",
                             "drawer_open": np.float32(opening), "handle_xyz": d.site_xpos[h_site].astype(np.float32).copy(),
                             "elbow_xyz": d.xpos[b_el].astype(np.float32).copy(),
                             "wrist_xyz": d.xpos[b_wr].astype(np.float32).copy()})
            f_prev = f
            arm.set_grip(closed)
            arm.step(q_c)
            # ---------------- events
            p_now = arm.tcp()[0]
            if not expert_on and not args.replay:
                tgt_prev = pos_t[0].detach().cpu().numpy().astype(float)
                track.append(float(np.linalg.norm(p_now - tgt_prev)))
                if args.traj_dir:
                    for k_, v_ in (("t", t), ("target", tgt_prev), ("tcp", p_now.copy()), ("handle", d.site_xpos[h_site].copy()),
                                   ("cube", d.xpos[obj].copy()), ("closed", float(closed)),
                                   ("opening", -float(d.qpos[sl_adr])), ("q", arm.q().copy())):
                        trj[k_].append(np.asarray(v_, float))
            opening = -float(d.qpos[sl_adr])
            if not ev["opened"] and opening > D["open"] - 0.01:
                ev["opened"], ev["t_open"] = True, t
            cz = d.xpos[obj]; cl = to_loc(cz)
            if not ev["out"] and closed and cz[2] > D["wall_z"] + HALF and np.linalg.norm(cz - p_now) < 0.04:
                ev["out"], ev["t_grasp"] = True, t
            if t % 5 == 0 and not args.replay:
                link_cl.append((true_link_clear(), post[0]["sE"] if post[0] else float("nan"), args.posture))
            if ev["hit"] is None:
                h_ = hit_desk()
                if h_ is not None:
                    ev["hit"] = h_[0]
                    ev["hit_info"] = (f"{h_[0]} -> {h_[1]} {h_[2]:.1f} mm at t{t} ({'expert' if expert_on else 'core'}, "
                                      f"drawer {opening:.3f}, gripper {'closed' if closed else 'open'}, "
                                      f"cube {'out' if ev['out'] else 'in drawer'})")
            if args.trace > ep and t % 30 == 0:
                gl = (f" | track {1000 * track[-1]:.0f} mm" if track else "") + (f" | gc {gc.last['pos_mm']:.1f} mm clear {gc.last['clear_mm']:.0f} mm ({gc.last.get('near', '')}) elbow-hint "
                      f"{gc.last['elbow_deg']:.0f} deg sigma {post[0]['sE'] if post[0] else float('nan'):.3f} rad"
                      if gc is not None and gc.last else "")
                rp = f" | replay {rep['i']}/{len(rep['g'])}" if rep is not None else ""
                an = f" | anchor {blend.last_alpha:.2f} {blend.last_sel}" if blend is not None else ""
                pe = ""
                if obs:
                    tr_ = {"handle": d.site_xpos[h_site], "cube": d.xpos[obj]}
                    pe = " | seen-true " + " ".join(
                        f"{o} {1000 * np.linalg.norm(obs[o] - tr_[o]):.0f}mm" if obs.get(o) is not None else f"{o} -"
                        for o in ("handle", "cube") if o in obs)
                print(f"    t{t:4d} {'EXPERT' if expert_on else 'core  '} tcp {np.round(p_now, 3)} closed {int(closed)} drawer "
                      f"{opening:.3f} cube {np.round(cz, 3)}{an}{gl}{rp}{pe}", flush=True)
            if renderer is not None and ep in vid_eps and t % 2 == 0:
                video_frame()
            # ---------------- next observation
            qn = arm.qt()
            zh.pop(0); zh.append(arm.feat(qn)[0, :9])
            if use_tcp:
                th.pop(0); th.append(tcp_tok(qn))
            fh.pop(0); fh.append(arm.finger())
            tok, obs = observe(closed, p_now)
            if oh is not None:
                oh.pop(0); oh.append(tok)
            c = d.xpos[obj]
            placed = (np.linalg.norm(c[:2] - place[:2]) < max(args.succ_mm, 20.0) / 1000 and abs(c[2] - HALF) < 0.01
                      and not closed and d.xmat[obj].reshape(3, 3)[2, 2] > 0.95)
            n_placed = n_placed + 1 if placed else 0
            if placed and (np.linalg.norm(p_now - c) > 0.06 or n_placed > 60):   # released, hand away
                break
            if rep is not None and rep["i"] >= len(rep["g"]) - 1 and rep["wait"] > 60:
                break
        if intervals and intervals[-1][1] is None:
            intervals[-1][1] = len(rows)
        c = d.xpos[obj]; Rc = d.xmat[obj].reshape(3, 3)
        err = float(np.linalg.norm(c[:2] - place[:2]) * 1000)
        upright = Rc[2, 2] > 0.95
        yerr = float(abs(np.degrees((np.arctan2(Rc[1, 0], Rc[0, 0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4)))
        resting = abs(c[2] - HALF) < 0.01
        still_open = -float(d.qpos[sl_adr]) > D["open"] - 0.01
        rest_ok = resting and upright and not closed and still_open
        ok = err < args.succ_mm and yerr < args.succ_yaw and rest_ok and ev["hit"] is None
        cause = ("ok" if ok else ev["why"] or ("hit desk/drawer (" + ev["hit"] + ")" if ev["hit"] else
                 "drawer not opened" if not ev["opened"] else "cube not taken out" if not ev["out"] else
                 "still held" if closed else "tipped" if not upright else
                 f"placed off ({err:.0f} mm)" if err >= args.succ_mm else f"yaw off ({yerr:.0f} deg)" if yerr >= args.succ_yaw
                 else "not resting on the table" if not resting else
                 f"drawer pushed back ({-float(d.qpos[sl_adr]) * 1000:.0f} mm open)"))
        placed_ok = err < args.succ_mm and yerr < args.succ_yaw and rest_ok      # the task outcome, contacts aside
        strict = err < 20.0 and rest_ok and ev["hit"] is None                    # (key kept) loose: 20 mm, no yaw
        res.append(dict(placed=placed_ok, strict=strict, ok=ok, opened=ev["opened"], out=ev["out"], err=err, yaw=yerr, cause=cause, steps=t + 1,
                        n_int=ev["n_int"]))
        sel = {s_: ev["sel"].count(s_) for s_ in set(ev["sel"])}
        print(f"  ep{ep:3d}: {'SUCCESS' if ok else 'fail   '} drawer {'open' if ev['opened'] else '----'} "
              f"cube {'out' if ev['out'] else '---'} place err {err:6.1f} mm yaw {yerr:4.1f} deg | {cause} | "
              f"{t + 1} steps" + (f" | interventions {ev['n_int']}" if args.mode == "dagger" else "") +
              (f" | anchor steps {sel}" if blend is not None else "") +
              f" | start: cube yaw {np.degrees(cyaw):+5.1f} deg, tape ({place[0]:.2f}, {place[1]:+.2f})" +
              (f" | held-object steps {att['n']}" if args.attach and not args.replay else ""),
              flush=True)
        if ev["hit"]:
            print(f"        first contact: {ev['hit_info']}", flush=True)
        if args.traj_dir and trj["t"]:
            Path(args.traj_dir).mkdir(parents=True, exist_ok=True)
            fn = Path(args.traj_dir) / f"{tag}_ep{ep:03d}.npz"
            np.savez(fn, **{k_: np.stack(v_) for k_, v_ in trj.items()}, place=np.asarray(place, float), ok=ok, cause=cause,
                     robot=ROBOT, gc_vlim=args.gc_vlim, control_hz=CONTROL_HZ)
            print(f"    [traj] {fn}")
        if renderer is not None and ep in vid_eps and vstore["overview"]:
            video_save(ep, ok)
        if args.mode == "dagger" and rows and any(b - a >= K + 1 for a, b in intervals):
            df = pd.DataFrame(rows)
            df["frame_index"] = np.arange(len(df)); df["episode_index"] = kept
            df["timestamp"] = df["frame_index"] / CONTROL_HZ
            df["index"] = np.arange(n_frames, n_frames + len(df)); df["task_index"] = 0
            fn = f"episode_{kept:06d}.parquet"
            df.to_parquet(OUT / fn)
            exp_frames[fn] = [[int(a), int(b)] for a, b in intervals if b > a]
            json.dump(exp_frames, open(OUT.parent.parent / "expert_frames.json", "w"))
            # vision_dataset applies expert_frames only together with dagger_meta.json (branch point 0 = whole episode)
            json.dump({k_: 0 for k_ in exp_frames}, open(OUT.parent.parent / "dagger_meta.json", "w"))
            n_frames += len(df); kept += 1
    # ------------------------------------------------------------------ summary
    n = len(res)
    k_ok = sum(r_["ok"] for r_ in res)
    lo_, hi_ = _wilson(k_ok, n)
    causes = {}
    for r_ in res:
        key = r_["cause"].split(" (")[0] if r_["cause"].startswith(("placed off", "yaw off")) else r_["cause"]
        causes[key] = causes.get(key, 0) + 1
    print(f"\n[{args.mode}] {args.ckpt or 'replay ' + args.replay}  robot {ROBOT}  control {CONTROL}"
          f"{' posture ' + args.posture + ' scene ' + args.gc_scene if CONTROL == 'generic' else ''}  seed {args.seed}  {n} episodes ({time.time() - t0:.0f}s)")
    print(f"  success {k_ok}/{n} = {100 * k_ok / max(1, n):.0f}% (95% CI {100 * lo_:.0f}-{100 * hi_:.0f}%) | drawer opened "
          f"{sum(r_['opened'] for r_ in res)}/{n} | cube taken out {sum(r_['out'] for r_ in res)}/{n}")
    k_s = sum(r_["strict"] for r_ in res); k_p = sum(r_["placed"] for r_ in res)
    print(f"  (success = {args.succ_mm:.0f} mm + yaw < {args.succ_yaw:.0f} deg)  loose (20 mm, no yaw, as the expert data) "
          f"{k_s}/{n} = {100 * k_s / max(1, n):.0f}% | success ignoring desk contacts {k_p}/{n} = {100 * k_p / max(1, n):.0f}%")
    okr = [r_ for r_ in res if r_["ok"]]
    if okr:
        print(f"  successful: place err median {np.median([r_['err'] for r_ in okr]):.1f} mm, yaw err median "
              f"{np.median([r_['yaw'] for r_ in okr]):.1f} deg, steps median {np.median([r_['steps'] for r_ in okr]):.0f}")
    print(f"  causes {causes}")
    if link_cl:
        L_ = np.array([(c_, s_) for c_, s_, _ in link_cl], float)
        sg_ = L_[:, 1]
        parts = []
        for lo_s, hi_s, nm in ((0, 0.01, "sigma < 0.01"), (0.01, 0.05, "0.01-0.05"), (0.05, 1e9, "> 0.05")):
            mk = np.isfinite(sg_) & (sg_ >= lo_s) & (sg_ < hi_s)
            if mk.sum():
                parts.append(f"{nm}: p10 {1000 * np.percentile(L_[mk, 0], 10):.0f} mm, min {1000 * L_[mk, 0].min():.0f}")
        print(f"  arm links vs desk/drawer (TRUE geometry, measurement only): median {1000 * np.median(L_[:, 0]):.0f} mm, "
              f"p10 {1000 * np.percentile(L_[:, 0], 10):.0f}, p1 {1000 * np.percentile(L_[:, 0], 1):.0f}, min "
              f"{1000 * L_[:, 0].min():.0f}, steps < 20 mm {100 * np.mean(L_[:, 0] < 0.02):.1f}%"
              + (" | by hint sigma: " + " | ".join(parts) if parts else ""))
    if track:
        tr = 1000 * np.array(track)
        print(f"  tracking (actual TCP after the step vs the core's target for that step): median {np.median(tr):.1f} mm, "
              f"p90 {np.percentile(tr, 90):.1f}, p99 {np.percentile(tr, 99):.1f}")
    if gstats:
        g_ = np.array(gstats)
        print(f"  generic control: TCP residual median {np.median(g_[:, 0]):.2f} mm (p99 {np.percentile(g_[:, 0], 99):.1f}), "
              f"min clearance {np.nanmin(g_[:, 1]):.0f} mm, elbow vs hint median {np.nanmedian(g_[:, 2]) if np.isfinite(g_[:, 2]).any() else float('nan'):.0f} deg, "
              f"{np.median(g_[:, 3]):.1f} ms/step")
        ok_ = np.isfinite(g_[:, 2]) & np.isfinite(g_[:, 4])
        if ok_.any():
            parts = []
            for lo_s, hi_s, nm in ((0, 0.01, "sigma < 0.01 rad (posture matters)"), (0.01, 0.05, "0.01-0.05"),
                                   (0.05, 1e9, "> 0.05 (free)")):
                mk = ok_ & (g_[:, 4] >= lo_s) & (g_[:, 4] < hi_s)
                if mk.sum():
                    parts.append(f"{nm}: {np.median(g_[mk, 2]):.0f} deg (p90 {np.percentile(g_[mk, 2], 90):.0f}, "
                                 f"{100 * mk.mean():.0f}% of steps)")
            print("  elbow vs posture hint by the hint's sigma: " + " | ".join(parts))
    if args.perc_diag and perc_rows:
        P = np.array([r_[2:] for r_ in perc_rows], float)            # closed, n_geo_visible, n_used_views, err, cA, cB
        names = np.array([r_[1] for r_ in perc_rows])
        np.savez(Path(R) / "logs" / f"perc_diag_{tag}.npz", obj=names, ep=np.array([r_[0] for r_ in perc_rows]), rows=P)
        print(f"\n  [perception] {ROBOT}: per object and gripper state | occluded = seen by no camera (ray cast) | "
              f"missed = seen geometrically but the encoder gave no position | wrong = estimate > 2 cm off")
        print(f"  {'object':7s} {'grip':6s} {'steps':>6s} | {'geo seen 2/1/0 cams':>19s} | {'err med':>7s} {'p90':>6s} mm | "
              f"{'missed':>6s} {'wrong':>6s} | {'conf A/B (seen)':>15s}")
        for o in OBJS:
            for cl_ in (0, 1):
                mk = (names == o) & (P[:, 0] == cl_)
                if mk.sum() == 0:
                    continue
                Q = P[mk]; g = Q[:, 1]; e = Q[:, 3]; vis_ = g > 0
                missed = np.mean(np.isnan(e[vis_])) if vis_.any() else np.nan
                wrong = np.mean(e[vis_ & ~np.isnan(e)] > 0.02) if (vis_ & ~np.isnan(e)).any() else np.nan
                print(f"  {o:7s} {'closed' if cl_ else 'open':6s} {mk.sum():6d} | {np.mean(g == 2):5.0%} {np.mean(g == 1):5.0%} "
                      f"{np.mean(g == 0):5.0%} | {1e3 * np.nanmedian(e):7.1f} {1e3 * np.nanpercentile(e, 90):6.1f}    | "
                      f"{missed:6.0%} {wrong:6.0%} | {np.mean(Q[vis_, 4]) if vis_.any() else np.nan:5.2f} "
                      f"{np.mean(Q[vis_, 5]) if vis_.any() else np.nan:5.2f}")
        print(f"  rows -> logs/perc_diag_{tag}.npz")
    if args.mode == "dagger":
        print(f"[dagger] {kept} episodes -> {OUT}  expert frames -> {OUT.parent.parent / 'expert_frames.json'}  "
              f"(interventions {sum(r_['n_int'] for r_ in res)})")


def _wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


if __name__ == "__main__":
    main()