#!/usr/bin/env python3
"""Does the arm / gripper hide the cube or the tape from the lab webcams (REAL_SCENE=1)?

Runs scripted pick-and-place episodes in the lab scene with the real arm (default ur5e_2f140), driven by the generic
control layer and the joint tracker exactly as in eval:  start -> hover over cube -> descend -> close -> lift ->
carry over the tape -> lower -> open -> retreat.  Cube / tape are sampled in build_scene.REAL_USABLE_XY.
Every --every control steps each camera renders a segmentation image twice (arm shown / arm hidden); the visible
fraction of an object = its pixels with the arm / its pixels without the arm (1 = free, 0 = fully hidden).

Output: per phase, how often each object is seen (visible fraction >= --thr) by camA, camB, both, none, plus
contact sheets of the worst frames (<out>/worst_<obj>.jpg) and an npz with every number.

  cd ~/cross_embody && REAL_SCENE=1 python check_occlusion_real.py --robot ur5e_2f140 --n 20 --out logs/occl_real
"""
import argparse, os, sys, time
os.environ["REAL_SCENE"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
R = os.path.expanduser("~/cross_embody")
sys.path[:0] = [R, os.path.join(R, "fr3_pick_gen", "scripts")]
import mujoco, numpy as np, torch, cv2

ap = argparse.ArgumentParser()
ap.add_argument("--robot", default="ur5e_2f140")
ap.add_argument("--n", type=int, default=20, help="episodes")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--every", type=int, default=2, help="render every N control steps")
ap.add_argument("--thr", type=float, default=0.3, help="object counts as seen above this visible fraction")
ap.add_argument("--wh", type=int, nargs=2, default=[640, 360], help="render size (16:9 like the 1280x720 webcams)")
ap.add_argument("--hover", type=float, default=0.15, help="hover / lift height of the TCP above the grasp height [m]")
ap.add_argument("--out", default="logs/occl_real")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import build_scene as BS
os.environ["NEW_ARM"] = a.robot
import build_scene_arm as BA
from decision_core.arm_io import SimArm, robot_entry
from decision_core.generic_control import GenericControl, BoxScene
from fk_encoder.fk_encoder import FKEncoder

name = robot_entry(a.robot)
spec = BA.build_spec()
if spec.body("place_target") is None:              # older scene files: add the 7 cm yellow tape square (as build_scene)
    tape = spec.worldbody.add_body(name="place_target", mocap=True, pos=[0.45, -0.1, BS.TABLE_TOP_Z + 0.0004])
    hs, w = 0.035, 0.010
    for nm, size, pos in (("n", [hs, w / 2, 0.0004], [0, hs - w / 2, 0]), ("s", [hs, w / 2, 0.0004], [0, -hs + w / 2, 0]),
                          ("w", [w / 2, hs, 0.0004], [-hs + w / 2, 0, 0]), ("e", [w / 2, hs, 0.0004], [hs - w / 2, 0, 0])):
        tape.add_geom(name=f"place_target_{nm}", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos,
                      rgba=[0.95, 0.80, 0.10, 1.0], contype=0, conaffinity=0)
m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
arm = SimArm(m, d, name, "cpu", verbose=False)
U = BS.REAL_USABLE_XY
OBJ_Z = BS.TABLE_TOP_Z + 0.025                       # cube centre on the table = grasp height of the TCP
B = mujoco.mjtObj.mjOBJ_BODY
oj = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")]
ovj = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")]
tape_b = mujoco.mj_name2id(m, B, "place_target"); tape_mocap = m.body_mocapid[tape_b]
def set_tape(xy):
    if tape_mocap >= 0: d.mocap_pos[tape_mocap] = [*xy, BS.TABLE_TOP_Z + 0.0004]
    else: m.body_pos[tape_b][:2] = xy

def subtree(root):
    out = set()
    for b in range(m.nbody):
        x = b
        while x > 0:
            if x == root: out.add(b); break
            x = m.body_parentid[x]
    return out
obj_g = {k: [g for g in range(m.ngeom) if m.geom_bodyid[g] in subtree(mujoco.mj_name2id(m, B, n))]
         for k, n in (("cube", "object"), ("tape", "place_target"))}
robot_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm.robot_b]
m.geom_group[robot_g] = 5                            # group 5 = the arm; switched off for the "arm hidden" render
opt_on, opt_off = mujoco.MjvOption(), mujoco.MjvOption()
opt_on.geomgroup[:] = 1; opt_off.geomgroup[:] = 1; opt_off.geomgroup[5] = 0
W, H = a.wh
m.vis.global_.offwidth, m.vis.global_.offheight = max(W, 640), max(H, 480)
rseg = mujoco.Renderer(m, H, W); rseg.enable_segmentation_rendering()
rrgb = mujoco.Renderer(m, H, W)
CAMS = ("camA", "camB")

def vis_frac():
    out = {}
    for c in CAMS:
        cnt = []
        for opt in (opt_on, opt_off):
            rseg.update_scene(d, camera=c, scene_option=opt); s = rseg.render()
            ids = s[..., 0][s[..., 1] == mujoco.mjtObj.mjOBJ_GEOM]
            cnt.append({k: int(np.isin(ids, g).sum()) for k, g in obj_g.items()})
        out[c] = {k: (cnt[0][k] / cnt[1][k] if cnt[1][k] > 20 else np.nan) for k in obj_g}
    return out

# gripper-down orientation: the FR3 home TCP frame (same as the training data)
fk = FKEncoder("fr3", os.path.join(R, "configs", "robots.yaml"), project_root=R)
f0 = fk.forward(torch.tensor([[0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785]]))[0].numpy()
def r6R(r6):
    x, y = r6[:3] / np.linalg.norm(r6[:3]), r6[3:]; y = y - x * (x @ y); y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)
R0 = r6R(f0[3:9])
def r6_yaw(psi):
    c, s = np.cos(psi), np.sin(psi); Rt = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R0
    return torch.tensor(np.r_[Rt[:, 0], Rt[:, 1]], dtype=torch.float32)

tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
gc = GenericControl(arm.enc, arm.lim, arm.wrap, BoxScene(), tcp_frac=0.0)
gc.scene.update_from_mujoco(m, d, [tg])



rng = np.random.default_rng(a.seed)
PH = ("approach", "grasp", "carry", "place", "retreat")
rows, worst = [], {k: [] for k in obj_g}
t0 = time.time()
for ep in range(a.n):
    while True:
        c_xy = rng.uniform([U[0], U[2]], [U[1], U[3]]); t_xy = rng.uniform([U[0], U[2]], [U[1], U[3]])
        if np.linalg.norm(c_xy - t_xy) > 0.10: break
    yaw = rng.uniform(-np.pi / 4, np.pi / 4)
    mujoco.mj_resetData(m, d)
    d.qpos[oj:oj + 7] = [*c_xy, OBJ_Z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    set_tape(t_xy)
    arm.set_q(arm.seed); arm.set_grip(False); mujoco.mj_forward(m, d)
    r6 = r6_yaw(yaw)
    up = OBJ_Z + a.hover
    wps = [("approach", [*c_xy, up], 40), ("grasp", [*c_xy, OBJ_Z], 30), ("grasp", "close", 20),
           ("carry", [*c_xy, up], 25), ("carry", [*t_xy, up], 40), ("place", [*t_xy, OBJ_Z + 0.002], 30),
           ("place", "open", 15), ("retreat", [*t_xy, up], 25)]
    q = torch.tensor(arm.q(), dtype=torch.float32)
    qs = gc.start(torch.tensor([*c_xy, up], dtype=torch.float32), r6, q, gen=torch.Generator().manual_seed(ep))
    for i in range(40):                               # glide to the start branch (not rendered)
        arm.step((q + (qs - q) * (i + 1) / 40).numpy())
    q = qs; p_prev = np.array([*c_xy, up]); k = 0
    for ph, w, n in wps:
        for i in range(n):
            if w == "close" or w == "open":
                arm.set_grip(w == "close"); arm.step(q.numpy())
            else:
                p = p_prev + (np.array(w) - p_prev) * min(1.0, (i + 1) / (0.7 * n))
                q = gc.solve(q, torch.tensor(p, dtype=torch.float32), r6)
                arm.step(q.numpy())
            k += 1
            if k % a.every: continue
            v = vis_frac(); tcp = arm.tcp()[0]
            rows.append((ep, PH.index(ph), *[v[c][o] for c in CAMS for o in ("cube", "tape")], *tcp))
            for o in obj_g:
                best = np.nanmin([v[c][o] for c in CAMS])   # the worse camera
                if np.isfinite(best): worst[o].append((best, ep, k, ph, d.qpos.copy(), t_xy.copy()))
        if w not in ("close", "open"): p_prev = np.array(w)
    cube_z = d.qpos[oj + 2]
    print(f"ep {ep:2d} cube {c_xy.round(3)} tape {t_xy.round(3)} | cube ends {np.linalg.norm(d.qpos[oj:oj+2]-t_xy)*1000:5.1f} mm "
          f"from tape, z {cube_z:.3f}  ({time.time() - t0:.0f}s)", flush=True)

A = np.array(rows, float)
np.savez(os.path.join(a.out, "occlusion.npz"), rows=A, cols=np.array(
    ["ep", "phase", "A_cube", "A_tape", "B_cube", "B_tape", "tcp_x", "tcp_y", "tcp_z"]))
print(f"\n{name}, {a.n} episodes, seen = visible fraction >= {a.thr} (arm shown vs hidden)")
for o, ia, ib in (("cube", 2, 4), ("tape", 3, 5)):
    print(f"\n{o:5s} {'phase':9s} {'camA':>6s} {'camB':>6s} {'both':>6s} {'none':>6s}  {'median vis A/B':>15s}")
    for pi, ph in enumerate(PH):
        S = A[A[:, 1] == pi]; va, vb = np.nan_to_num(S[:, ia]), np.nan_to_num(S[:, ib])
        sa, sb = va >= a.thr, vb >= a.thr
        print(f"      {ph:9s} {sa.mean():6.0%} {sb.mean():6.0%} {(sa & sb).mean():6.0%} {(~sa & ~sb).mean():6.0%}"
              f"  {np.median(va):6.2f} / {np.median(vb):4.2f}")

# contact sheet: the 6 frames where the object is worst seen (worse camera lowest), both cameras side by side
for o, L in worst.items():
    L.sort(key=lambda x: x[0]); tiles = []
    for best, ep, k, ph, qpos, mp in L[:6]:
        d.qpos[:] = qpos; set_tape(mp); mujoco.mj_forward(m, d); row = []
        for c in CAMS:
            rrgb.update_scene(d, camera=c, scene_option=opt_on); im = cv2.cvtColor(rrgb.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(im, f"{c} ep{ep} {ph} worse-camera vis {best:.2f}", (10, 28), 0, 0.7, (0, 255, 255), 2); row.append(im)
        tiles.append(np.hstack(row))
    if tiles: cv2.imwrite(os.path.join(a.out, f"worst_{o}.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"\nsaved {a.out}/occlusion.npz, worst_cube.jpg, worst_tape.jpg")