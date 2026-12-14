#!/usr/bin/env python3
"""Two fixed cameras: render each episode frame, encode it, triangulate -- keep ONLY the numbers, no images.

For every episode_*.parquet (expert or DAgger data), replays the recorded states in two scenes (camera A and B,
same world: same colours / lights per episode, each camera with its own extrinsic jitter = a slightly-off mount
that has been calibrated) and for every frame:
  render A and B (JPEG round trip, like the training images) -> encoder -> keypoint (u, v) + heatmap confidence
  per camera for cube and tape -> triangulate.py -> 3D position of cube and tape in the world / robot-base frame
Single-view fallback: the tape always lies on the table (z = table); the cube only while the gripper is open.
Every --pair_every frames the arm gets other colours and the frame is encoded again (pair_swap augmentation).

Output: <out>/ep_000123.npz
  uv (F, cam, obj, 2) px | conf (F, cam, obj) | xyz (F, obj, 3) m, NaN if not observable | nviews (F, obj) 0/1/2
  reproj (F, obj) px | cam_K (cam, 3, 3) | cam_pos (cam, 3) | cam_xmat (cam, 9)   [what calibration would give]
  true_uv (F, cam, obj, 2) | cube_pos (F, 3) | place_pos (3,)                       [labels, diagnostics only]
  pair_frames (P,) | uv_pair (P, cam, obj, 2) | conf_pair | xyz_pair | nviews_pair
obj = the encoder's objects in its order (saved as 'objs'): cube, tape (+ handle for the drawer).  ~10 kB/episode.

DRAWER task (TASK=drawer, pass --handle drawer_handle like gen_vision_data.py; encoder trained with
--objs cube,tape,handle --yaw_objs cube): the recorded drawer opening and cube orientation are replayed, and
  handle    third object; single-view fallback = the handle's height (fixed furniture) or the last position
  cube      single-view fallback = the plane it rests on: the drawer floor if the ray lands inside the drawer
            (its opening estimated from the OBSERVED handle -- label-free), else the table; while it is in the hand
            (gripper closed AND the cube near the TCP) the last position (prior), never a plane
  yaw       cube yaw (world, mod 90 deg) from the encoder's yaw head, the two cameras fused (weighted by the cube
            confidence, as 4-fold unit vectors): yaw (F,) rad, yaw_ok (F,) 1 = trusted, yaw_cam (F, cam, 2)
  labels    handle_pos (F, 3), cube_yaw_true (F,), drawer_open (F,)                    [diagnostics only]

  cd ~/cross_embody/vision
  python render_encode_2cam.py $P --encoder runs/vis2_fusion/best.pt \\
      --episodes ~/cross_embody/fr3_pick_gen/datasets/expert_pp_v3/data/chunk-000 \\
      --out ~/cross_embody/fr3_pick_gen/datasets/expert_pp_v3/tokens2 --workers 4
"""
import argparse, glob, io, os, sys, time

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import gen_vision_data as G  # noqa: E402
from triangulate import triangulate  # noqa: E402

CAM_A = [0.85, 0.65, 0.50]
CAM_B = [0.85, -0.65, 0.50]
LOOKAT = [0.475, 0.025, 0.0]
# REAL_SCENE=1: the two lab webcams are cameras 'camA' / 'camB' of the scene (build_scene.REAL_CAMS: own pose, own
# look-at point, own fovy). cam_args(k) gives the gen_vision_data arguments of camera k for either set-up.
REAL = os.environ.get("REAL_SCENE", "0") == "1"
REAL_CAM_NAMES = ("camA", "camB")


def cam_args(k, width, height, fovy=42.0, cams=(CAM_A, CAM_B), lookat=LOOKAT):
    if REAL:
        return ["--width", str(width), "--height", str(height), "--cam_name", REAL_CAM_NAMES[k]]
    return ["--width", str(width), "--height", str(height), "--fovy", str(fovy), "--cam_name=",
            "--cam_lookat", *map(str, lookat), "--cam_pos", *map(str, cams[k])]


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--camA", type=float, nargs=3, default=CAM_A)
    ap.add_argument("--camB", type=float, nargs=3, default=CAM_B)
    ap.add_argument("--lookat", type=float, nargs=3, default=LOOKAT)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fovy", type=float, default=42.0)
    ap.add_argument("--pair_every", type=int, default=5)
    ap.add_argument("--jpeg", type=int, default=92)
    ap.add_argument("--min_conf", type=float, default=0.3, help="a view is used for triangulation above this confidence")
    ap.add_argument("--vis_gate", type=float, default=0.0,
                    help="a view is used only if the encoder's visibility head says >= this (0 = off, heatmap confidence "
                         "only). Drawer: 0.5 -- a heatmap still peaks somewhere when the cube is hidden in the closed drawer")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--oracle_uv", action="store_true",
                    help="diagnostic: the true projections (confidence 1, true yaw) instead of the encoder -- checks the "
                         "triangulation / plane / yaw-fusion logic alone, NOT for training")
    a, rest = ap.parse_known_args()
    common = ["--ee_site", "tcp_site", "--cube", "object", "--table_geom", "table_top", "--n_occ", "0",
              "--p_distractor", "0"]
    gs = [G.parse_args(rest + common + cam_args(k, a.width, a.height, a.fovy, (a.camA, a.camB), a.lookat))
          for k in range(2)]
    if REAL:
        print(f"[cameras] REAL_SCENE=1: lab webcams {REAL_CAM_NAMES} (pose and fovy from build_scene.REAL_CAMS)")
    return a, gs


def jpeg(rgb, q):
    if not q:
        return rgb
    buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format="JPEG", quality=q)
    return np.array(Image.open(buf).convert("RGB"))


def worker(job):
    a, gs, files, wid = job
    import torch
    import torch.nn.functional as F
    from object_latent import load_any_encoder
    from kp_conf import heatmap_conf
    from triangulate import ray
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc, in_hw, _ = load_any_encoder(a.encoder, dev)
    scenes = [G.Scene(g) for g in gs]
    W, H = a.width, a.height
    table_z = scenes[0].a.table_z or 0.0
    half = scenes[0].cube_half_h
    NAMES = list(a.enc_objs); NO = len(NAMES)
    s0 = scenes[0]
    objmap = {"cube": "cube", "tape": "tape", "handle": "handle"}
    for nm in NAMES:
        if getattr(s0, objmap.get(nm, nm), None) is None:
            raise SystemExit(f"encoder object '{nm}' is not in the scene (drawer: TASK=drawer and --handle drawer_handle)")
    obj_of = lambda sc, nm: getattr(sc, objmap[nm])
    IC, IT = NAMES.index("cube"), NAMES.index("tape")
    IH = NAMES.index("handle") if "handle" in NAMES else None
    DR = s0.drawer                                           # drawer geometry (build_scene.DRAWER) or None
    if DR is not None:
        mujoco.mj_forward(s0.m, s0.d)
        hx_loc = float(DR["handle"][0])
        handle_z = float(s0.handle.pos(s0.d)[2])                 # fixed furniture height (drawer slides horizontally)
        floor_z = float(DR["origin"][2] + DR["bottom_z"]) + half  # cube centre resting on the drawer floor
        to_loc = lambda p: DR["R"].T @ (np.asarray(p, float) - DR["origin"])

    def in_drawer(p, opening):
        """is the point (resting cube) inside the drawer interior at this opening?"""
        if DR is None or p is None:
            return False
        l = to_loc(p)
        return (DR["in_x"][0] - opening - 0.01 <= l[0] <= DR["in_x"][1] - opening + 0.01) and abs(l[1]) <= DR["in_y"] + 0.01

    @torch.no_grad()
    def encode(imgs):
        UV, C, Y, VP = [], [], [], []
        for s in range(0, len(imgs), a.batch):
            x = torch.from_numpy(np.stack(imgs[s:s + a.batch])).to(dev).permute(0, 3, 1, 2).float() / 255.0
            if tuple(x.shape[-2:]) != tuple(in_hw):
                x = F.interpolate(x, size=tuple(in_hw), mode="bilinear", align_corners=False)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                o = enc(x)
            uv = o["uv"].float() / torch.tensor([in_hw[1], in_hw[0]], device=dev) * torch.tensor([W, H], device=dev)
            UV.append(uv.cpu().numpy()); C.append(heatmap_conf(o["prob"]).cpu().numpy())
            Y.append(o["yaw"].float().cpu().numpy() if "yaw" in o else np.zeros((len(uv), NO, 2), np.float32))
            VP.append(torch.sigmoid(o["vis_logit"].float()).cpu().numpy() if "vis_logit" in o
                      else np.ones((len(uv), NO), np.float32))
        c = np.concatenate(C); vp = np.concatenate(VP)
        if a.vis_gate > 0:                                    # hidden by the encoder's own visibility head -> unusable
            c = np.where(vp >= a.vis_gate, c, 0.0)
        return np.concatenate(UV), c, np.concatenate(Y), vp   # (N,obj,2) px, (N,obj), (N,obj,2), (N,obj)

    fin = lambda p: p is not None and np.all(np.isfinite(p))

    def cube_plane(uv2, c2, cams, opening):
        """single-view fallback plane of a RESTING cube: drawer floor if the most confident ray lands inside the
        drawer, else the table"""
        if DR is None:
            return table_z + half
        v = int(np.argmax(c2))
        o, dvec = ray(uv2[v], *cams[v])
        if abs(dvec[2]) > 1e-6:
            p = o + (floor_z - o[2]) / dvec[2] * dvec
            if in_drawer(p, opening):
                return floor_z
        return table_z + half

    def tri(uv2, c2, cams, closed, prior=None, tcp=None, opening=0.0, hprior=None):
        """prior: last cube position; the cube counts as IN THE HAND (no plane, prior only) while the gripper is
        closed and the last cube position is within 4 cm of the TCP. hprior: last handle position."""
        xyz, nv, err = np.full((NO, 3), np.nan), np.zeros(NO, int), np.full(NO, np.nan)
        in_hand = closed and fin(prior) and (tcp is None or np.linalg.norm(np.asarray(prior) - tcp) < 0.04)
        for k, nm in enumerate(NAMES):
            pr = None
            if nm == "cube":
                plane = None if in_hand else cube_plane(uv2[:, k], c2[:, k], cams, opening)
                pr = prior if in_hand else None
            elif nm == "tape":
                plane = table_z
            else:                                              # handle: fixed height; the last position as prior
                plane = handle_z if DR is not None else None
                pr = hprior if fin(hprior) else None
            q, info = triangulate(uv2[:, k], c2[:, k], cams, plane_z=plane, min_w=a.min_conf, prior=pr)
            if q is not None:
                xyz[k], nv[k] = q, len(info["views"])
                err[k] = float(np.max(info["err"])) if info["err"] is not None else np.nan
        return xyz, nv, err

    def fuse_yaw(y2, c2):
        """y2 (cam, 2) unit (cos 4psi, sin 4psi), c2 (cam,) cube confidence -> yaw (rad, mod 90 deg), ok"""
        w = np.where(c2 >= a.min_conf, c2, 0.0)
        if w.sum() <= 0:
            return np.nan, 0
        v = (w[:, None] * y2).sum(0) / w.sum()
        return float(np.arctan2(v[1], v[0]) / 4), int(np.linalg.norm(v) > 0.7)   # views agree within ~45 deg (4x)

    t0, n_done = time.time(), 0
    for f in files:
        e = int(os.path.basename(f).split("_")[1].split(".")[0])
        out = os.path.join(a.out, f"ep_{e:06d}.npz")
        if os.path.exists(out) and not a.overwrite:
            continue
        df = pd.read_parquet(f)
        st = np.stack(df["observation.state"].values); ob = np.stack(df["object_xyz"].values)
        place = np.asarray(df["place_xyz"].iloc[0], float)
        quat = np.stack(df["object_quat"].values) if "object_quat" in df else None
        closed = df["gripper_closed"].values > 0.5 if "gripper_closed" in df else np.zeros(len(df), bool)
        opening = df["drawer_open"].values.astype(float) if ("drawer_open" in df and DR is not None) else None
        Fn = len(df)
        cams = []
        for k, sc in enumerate(scenes):                      # same world for both cameras, own mount jitter
            m, d = sc.m, sc.d
            d.qpos[:] = sc.qpos_init
            sc.randomize_appearance(np.random.default_rng([a.seed, e]), np.random.default_rng([a.seed, e, 1000]))
            rj = np.random.default_rng([a.seed, e, 3000 + k])
            m.cam_pos[sc.cam] = sc.cam_pos0 + rj.normal(0, sc.a.cam_pos_std, 3)
            m.cam_quat[sc.cam] = G.quat_mul(sc.cam_quat0, G.small_rot_quat(rj, np.deg2rad(sc.a.cam_rot_std)))
            m.cam_fovy[sc.cam] = sc.fovy0 + rj.normal(0, sc.a.fovy_std)
            sc.tape.set_pose(m, d, place[0], place[1], 0.0)
            mujoco.mj_forward(m, d)
            cams.append((G.intrinsics(W, H, m.cam_fovy[sc.cam]), d.cam_xpos[sc.cam].copy(), d.cam_xmat[sc.cam].copy()))
        arm0 = [sc.m.geom_rgba[sc.robot_geoms].copy() for sc in scenes]
        rp = np.random.default_rng([a.seed, e, 2000])
        imgs, true_uv, pair_imgs, pairs = [], np.zeros((Fn, 2, NO, 2), np.float32), [], []
        enc_uv, enc_c, enc_y, enc_v = [], [], [], []                     # encoded in chunks: never hold a whole episode of images
        tcp = np.zeros((Fn, 3)); hpos = np.zeros((Fn, 3)); yaw_true = np.zeros(Fn)
        for i in range(Fn):
            if len(imgs) >= 4 * a.batch:
                u_, c_, y_, v_ = encode(imgs); enc_uv.append(u_); enc_c.append(c_); enc_y.append(y_); enc_v.append(v_)
                imgs = []
            for k, sc in enumerate(scenes):
                m, d = sc.m, sc.d
                d.qpos[sc.arm_q] = st[i, :len(sc.arm_q)]
                for j in sc.finger_j:
                    d.qpos[m.jnt_qposadr[j]] = st[i, len(sc.arm_q)]
                d.qpos[sc.cube.qadr:sc.cube.qadr + 3] = ob[i]
                d.qpos[sc.cube.qadr + 3:sc.cube.qadr + 7] = quat[i] if quat is not None else sc.cube.quat0
                if opening is not None:
                    d.qpos[sc.slide_adr] = -float(opening[i])
                mujoco.mj_forward(m, d)
                sc.r_rgb.update_scene(d, camera=sc.cam, scene_option=sc.opt)
                imgs.append(jpeg(sc.r_rgb.render(), a.jpeg))
                K, cp, cx = cams[k]
                for j_, nm in enumerate(NAMES):
                    true_uv[i, k, j_] = G.project(obj_of(sc, nm).pos(d), cp, cx, K)[0]
                if k == 0:
                    tcp[i] = d.site_xpos[sc.ee]
                    if sc.handle is not None:
                        hpos[i] = sc.handle.pos(d)
                    if quat is not None:
                        w_, x_, y_, z_ = quat[i]
                        yaw_true[i] = np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
            if a.pair_every and i % a.pair_every == 0:
                cols = None
                for k, sc in enumerate(scenes):              # the same other arm colours in both cameras
                    if cols is None:
                        sc.randomize_arm(rp); cols = sc.m.geom_rgba[sc.robot_geoms].copy()
                    else:
                        sc.m.geom_rgba[sc.robot_geoms] = cols
                    sc.r_rgb.update_scene(sc.d, camera=sc.cam, scene_option=sc.opt)
                    pair_imgs.append(jpeg(sc.r_rgb.render(), a.jpeg))
                    sc.m.geom_rgba[sc.robot_geoms] = arm0[k]
                pairs.append(i)
        if imgs:
            u_, c_, y_, v_ = encode(imgs); enc_uv.append(u_); enc_c.append(c_); enc_y.append(y_); enc_v.append(v_)
        uv, conf, yv = np.concatenate(enc_uv), np.concatenate(enc_c), np.concatenate(enc_y)
        visp = np.concatenate(enc_v).reshape(Fn, 2, NO)
        uv = uv.reshape(Fn, 2, NO, 2); conf = conf.reshape(Fn, 2, NO); yv = yv.reshape(Fn, 2, NO, 2)
        if a.oracle_uv:
            uv = true_uv.copy(); conf = np.ones_like(conf)
            conf[1::2, 1] = 0.0                               # every other frame camera B unusable: single-view paths
            yv[:, :, IC] = np.stack([np.cos(4 * yaw_true), np.sin(4 * yaw_true)], -1)[:, None]
        xyz = np.zeros((Fn, NO, 3), np.float32); nv = np.zeros((Fn, NO), np.int8); rep = np.zeros((Fn, NO), np.float32)
        yaw = np.full(Fn, np.nan, np.float32); yaw_ok = np.zeros(Fn, np.int8)
        last, hlast, op_est = None, None, 0.0
        state = []                                            # (cube prior, handle prior, opening) per frame, for pairs
        for i in range(Fn):
            state.append((last, hlast, op_est))
            xyz[i], nv[i], rep[i] = tri(uv[i], conf[i], cams, bool(closed[i]), last, tcp[i], op_est, hlast)
            if fin(xyz[i, IC]):
                last = xyz[i, IC].copy()
            if IH is not None and fin(xyz[i, IH]):
                hlast = xyz[i, IH].copy()
                op_est = float(np.clip(hx_loc - to_loc(hlast)[0], 0.0, DR["travel"]))   # opening from the handle
            yaw[i], yaw_ok[i] = fuse_yaw(yv[i, :, IC], conf[i, :, IC])
        P = len(pairs)
        if P:
            uvp, confp, _, _ = encode(pair_imgs)
            uvp = uvp.reshape(P, 2, NO, 2); confp = confp.reshape(P, 2, NO)
            xyzp = np.zeros((P, NO, 3), np.float32); nvp = np.zeros((P, NO), np.int8)
            for n, i in enumerate(pairs):
                pl, hl, op = state[i]
                xyzp[n], nvp[n], _ = tri(uvp[n], confp[n], cams, bool(closed[i]), pl, tcp[i], op, hl)
        else:
            uvp = confp = xyzp = nvp = np.zeros(0)
        np.savez(out, uv=uv.astype(np.float32), conf=conf.astype(np.float16), xyz=xyz, nviews=nv, reproj=rep,
                 cam_K=np.stack([c[0] for c in cams]), cam_pos=np.stack([c[1] for c in cams]),
                 cam_xmat=np.stack([c[2] for c in cams]), true_uv=true_uv, cube_pos=ob.astype(np.float32),
                 place_pos=place, pair_frames=np.array(pairs, int), uv_pair=uvp, conf_pair=confp, xyz_pair=xyzp,
                 nviews_pair=nvp, encoder=a.encoder, width=W, height=H, objs=np.array(NAMES),
                 yaw=yaw, yaw_ok=yaw_ok, yaw_cam=yv[:, :, IC].astype(np.float16), cube_yaw_true=yaw_true.astype(np.float32),
                 handle_pos=hpos.astype(np.float32), vis_prob=visp.astype(np.float16), vis_gate=a.vis_gate,
                 drawer_open=(opening if opening is not None else np.zeros(Fn)).astype(np.float32))
        n_done += 1
        if wid == 0:
            ce = np.linalg.norm(xyz[:, IC] - ob, axis=1) * 1000
            ti = int(np.flatnonzero(nv[:, IT] > 0)[0]) if (nv[:, IT] > 0).any() else 0
            te = np.linalg.norm(xyz[ti, IT, :2] - place[:2]) * 1000
            msg = (f"  worker0 ep {e} ({Fn} frames) cube 3D err median {np.nanmedian(ce):.1f} mm (p95 "
                   f"{np.nanpercentile(ce, 95):.1f}, seen {100 * np.mean(nv[:, IC] > 0):.0f}%), tape {te:.1f} mm")
            if IH is not None:
                he = np.linalg.norm(xyz[:, IH] - hpos, axis=1) * 1000
                ye = np.abs((yaw - yaw_true + np.pi / 4) % (np.pi / 2) - np.pi / 4) * 180 / np.pi
                ok = yaw_ok > 0
                msg += (f", handle {np.nanmedian(he):.1f} mm (p95 {np.nanpercentile(he, 95):.1f}), cube yaw "
                        f"{np.nanmedian(ye[ok]) if ok.any() else np.nan:.1f} deg (p95 "
                        f"{np.nanpercentile(ye[ok], 95) if ok.any() else np.nan:.1f}, trusted {100 * ok.mean():.0f}%)")
            print(msg + f" | {n_done}/{len(files)} ({(time.time() - t0) / n_done:.1f} s/ep)", flush=True)
    return n_done


def main():
    a, gs = parse()
    files = sorted(glob.glob(os.path.join(os.path.expanduser(a.episodes), "episode_*.parquet")))
    if a.only is not None:
        files = [f for f in files if int(os.path.basename(f).split("_")[1].split(".")[0]) in a.only]
    if not files:
        raise SystemExit(f"no episode_*.parquet in {a.episodes}")
    a.out = os.path.expanduser(a.out); a.encoder = os.path.abspath(os.path.expanduser(a.encoder))
    import torch
    ck = torch.load(a.encoder, map_location="cpu", weights_only=False)
    a.enc_objs = list(ck.get("objs", ("cube", "tape")))
    del ck
    print(f"[encoder] objects {a.enc_objs}")
    os.makedirs(a.out, exist_ok=True)
    chunks = [c.tolist() for c in np.array_split(np.array(files), max(1, a.workers)) if len(c)]
    jobs = [(a, gs, c, w) for w, c in enumerate(chunks)]
    t0 = time.time()
    if len(jobs) == 1:
        n = worker(jobs[0])
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            n = sum(pool.map(worker, jobs))
    # summary over everything in --out
    errs, tapes, two = [], [], []
    for f in sorted(glob.glob(os.path.join(a.out, "ep_*.npz")))[:300]:
        z = np.load(f)
        nm = [str(x) for x in z["objs"]] if "objs" in z else ["cube", "tape"]
        ic, it = nm.index("cube"), nm.index("tape")
        errs.append(np.linalg.norm(z["xyz"][:, ic] - z["cube_pos"], axis=1) * 1000)
        ti = int(np.flatnonzero(z["nviews"][:, it] > 0)[0]) if (z["nviews"][:, it] > 0).any() else 0
        tapes.append(np.linalg.norm(z["xyz"][ti, it, :2] - z["place_pos"][:2]) * 1000)
        two.append(np.mean(z["nviews"][:, ic] == 2))
    if errs:
        E = np.concatenate(errs)
        print(f"[summary] cube 3D error median {np.nanmedian(E):.2f} mm, p95 {np.nanpercentile(E, 95):.2f} mm, "
              f"not observable {100 * np.mean(~np.isfinite(E)):.1f}% | tape (goal) median {np.median(tapes):.2f} mm, "
              f"max {np.max(tapes):.2f} mm | cube seen by both cameras {100 * np.mean(two):.0f}% of frames")
    print(f"encoded {n} episodes -> {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())