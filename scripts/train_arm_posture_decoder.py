#!/usr/bin/env python3
"""
Stage 2b v3: a new arm's own POSTURE DECODER (control layer) -- the decision core gives only the TCP intent, this
decoder alone decides how THIS arm realises it from where it is now: posture / branch, tilt about the finger axis,
landing compensation while holding the cube. Trained like v2 (teacher = optimisation on the arm's own model,
student = MLP), but every label is "from these current joints, which posture should the arm take":

  A. random intents (as v2: grasp height .. carry height, gripper down, holding or not, any grasp tilt)
     -> teacher postures Q_A: the states the arm is really in
  B. pairs: current joints = Q_A + small noise, next intent = nearby (near_frac: TCP moved a few cm, yaw a few deg)
     or anywhere (a large move) -> teacher with continuity to the current joints -> label (posture, tilt)
  C. student: (intent, holding, grasp tilt, current joints) -> (next posture, tilt); output = current + change,
     so it stays continuous and changes branch only where the teacher did

  python scripts/train_arm_posture_decoder.py --arm kuka_iiwa14 --out checkpoints/arms/kuka_iiwa14_v5/decoder.pt

(below: the v2 docstring, still valid for part A)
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
ap.add_argument("--near_frac", type=float, default=0.7, help="part B: fraction of small moves")
ap.add_argument("--near_pos", type=float, default=0.04, help="part B small moves: TCP change std per axis [m]")
ap.add_argument("--near_yaw", type=float, default=8.0, help="part B small moves: yaw change std [deg]")
ap.add_argument("--ref_noise", type=float, default=3.0, help="part B: noise on the current joints [deg]")
ap.add_argument("--w_cont", type=float, default=1.0)
ap.add_argument("--cont_deg", type=float, default=15.0, help="continuity cost scale [deg]")
ap.add_argument("--extra_states", nargs="*", default=[],
                help="control-layer DAgger: decoder states saved by an evaluation (new_arm.py --dump_states): real "
                     "intents + current joints where the student failed; the teacher relabels them (from those joints) and "
                     "they are added to part B (x --extra_weight)")
ap.add_argument("--extra_keep", choices=["ok", "reached"], default="reached",
                help="which relabelled extra states the student learns: ok = all teacher checks passed; reached = the "
                     "teacher's best posture reaches the intent (position < 2 mm, orientation, table clearance) even if "
                     "it fails the soft preferences (3 deg limit margin, camera lines) -- the run-time IK keeps a 2 deg "
                     "margin, so these are the postures the arm uses anyway (default)")
ap.add_argument("--reach_rot_deg", type=float, default=5.0,
                help="--extra_keep reached: orientation error the teacher's posture may keep (the teacher's own check "
                     "is ~1 deg; the run-time IK weights orientation less and accepts a few degrees anyway)")
ap.add_argument("--extra_weight", type=int, default=3, help="how often each relabelled extra state is repeated")
ap.add_argument("--init", default="", help="start the student from this decoder.pt (fine-tuning)")
ap.add_argument("--out", default="", help="checkpoint path (default checkpoints/stage2_decoder_<arm><tag>.pt)")
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

import yaml
import mujoco
import train_stage2_align as TA
from fk_encoder.fk_encoder import FKEncoder
from decision_core.model import load_frozen_stage1, tcp_ik
from decision_core.arm_teacher import ArmTeacher, ArmPostureDecoder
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
out = a.out or os.path.join(R, "checkpoints", f"stage2_posture_decoder_{a.arm}{a.tag}.pt")
out = out if os.path.isabs(out) else os.path.join(R, out)
os.makedirs(os.path.dirname(out), exist_ok=True)
import hashlib, inspect, decision_core.arm_teacher as _AT
# the cache key covers everything the labels depend on: teacher code, the arm's robots.yaml entry, the sampling
_key = hashlib.md5((inspect.getsource(_AT) + repr(sorted(cfg.items())) + repr((a.n, a.seed, a.x, a.y, a.z, a.tilt_max,
                    a.teacher_iters, a.teacher_seeds, a.hold_frac))).encode()).hexdigest()[:8]
cache = os.path.join(R, "cache", f"decoder_teacher_{a.arm}{a.tag}_n{a.n}_s{a.seed}_{_key}.pt")
_keyB = hashlib.md5((_key + repr((a.near_frac, a.near_pos, a.near_yaw, a.ref_noise, a.w_cont, a.cont_deg))
                     ).encode()).hexdigest()[:8]
cacheB = os.path.join(R, "cache", f"posture_pairs_{a.arm}{a.tag}_n{a.n}_s{a.seed}_{_keyB}.pt")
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
    D = dict(P=P, R6=R6, H=H, G=Gt, Y=yaw, Q=torch.cat(Q), T=torch.cat(Tt), ok=torch.cat(ok), pos=torch.cat(pos),
             comp=torch.cat(comp))
    os.makedirs(os.path.dirname(cache), exist_ok=True); torch.save(D, cache)


# ------------------------------------------------------------------ B. pairs: from the current joints to the next intent
okA = D["ok"].cpu().numpy()
print(f"\n[part A] teacher postures: solved {okA.mean():.1%} of {len(okA)} intents")
if os.path.exists(cacheB):
    E = torch.load(cacheB, map_location=DEV); print(f"[part B] cache {cacheB}")
else:
    g2 = torch.Generator().manual_seed(a.seed + 1)
    idx = torch.nonzero(D["ok"]).flatten()
    n = len(idx)
    rnd = lambda *s: torch.rand(*s, generator=g2).to(DEV)
    rn = lambda *s: torch.randn(*s, generator=g2).to(DEV)
    Qref = D["Q"][idx] + math.radians(a.ref_noise) * rn(n, dof)
    Qref = torch.where(torch.as_tensor(wrap, device=DEV)[None], Qref, torch.max(torch.min(Qref, teacher.hi), teacher.lo))
    near = rnd(n) < a.near_frac
    lo3 = torch.tensor([a.x[0], a.y[0], a.z[0]], device=DEV); hi3 = torch.tensor([a.x[1], a.y[1], a.z[1]], device=DEV)
    P_far = lo3 + (hi3 - lo3) * rnd(n, 3)
    P_near = torch.max(torch.min(D["P"][idx] + a.near_pos * rn(n, 3), hi3), lo3)
    PB = torch.where(near[:, None], P_near, P_far)
    yawB = torch.where(near, D["Y"][idx] + math.radians(a.near_yaw) * rn(n), (rnd(n) - 0.5) * math.pi / 2)
    R6B = teacher.intent_down(yawB)
    HB, GB = D["H"][idx], D["G"][idx]                 # same holding state and grasp tilt as where it comes from
    Q2, T2, ok2, jmp, pos2, comp2 = [], [], [], [], [], []
    t0 = time.time()
    for i in range(0, n, a.batch_teacher):
        sl = slice(i, i + a.batch_teacher)
        q, t, info = teacher.solve(PB[sl], R6B[sl], iters=a.teacher_iters, n_seeds=a.teacher_seeds, hold=HB[sl],
                                   g=GB[sl], q_ref=Qref[sl], w_cont=a.w_cont, cont_deg=a.cont_deg)
        Q2.append(q); T2.append(t); ok2.append(info["ok"]); jmp.append(info["jump_deg"])
        pos2.append(info["pos_mm"]); comp2.append(info["comp_mm"])
        print(f"[part B] {min(i + a.batch_teacher, n)}/{n}  ok {info['ok'].float().mean():.1%}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    E = dict(P=PB, R6=R6B, H=HB, G=GB, Qref=Qref, near=near, Q=torch.cat(Q2), T=torch.cat(T2), ok=torch.cat(ok2),
             jump=torch.cat(jmp), pos=torch.cat(pos2), comp=torch.cat(comp2))
    torch.save(E, cacheB)

okB = E["ok"].cpu().numpy(); jB = E["jump"].cpu().numpy(); nr = E["near"].cpu().numpy()
print(f"\n[part B] teacher from the current joints: solved {okB.mean():.1%}")
for nm, m in (("small moves", nr & okB), ("large moves", ~nr & okB)):
    if m.any():
        print(f"   {nm:11s}: largest joint change median {np.median(jB[m]):5.1f} deg, p95 {np.percentile(jB[m], 95):5.1f} deg, "
              f"posture change > 60 deg in {np.mean(jB[m] > 60):.1%}")

# ------------------------------------------------------------------ B+. control-layer DAgger: the student's own failures
if a.extra_states:
    X = [torch.load(f, map_location=DEV) for f in a.extra_states]
    for f, x in zip(a.extra_states, X):
        if x.get("arm", a.arm) != a.arm:
            raise SystemExit(f"{f} was recorded on {x.get('arm')}, not {a.arm}")
    cat = lambda k: torch.cat([x[k].to(DEV).float() for x in X])
    PX, R6X, HX, GX, QX, FB = cat("P"), cat("R6"), cat("H"), cat("G"), cat("Qref"), cat("fb") > 0.5
    _keyX = hashlib.md5((_keyB + "".join(hashlib.md5(open(f, "rb").read()).hexdigest() for f in a.extra_states)
                         ).encode()).hexdigest()[:8]
    cacheX = os.path.join(R, "cache", f"posture_extra_v2_{a.arm}{a.tag}_{_keyX}.pt")
    if os.path.exists(cacheX):
        EX = torch.load(cacheX, map_location=DEV); print(f"[extra] cache {cacheX}")
    else:
        Q3, T3, ok3, jm3, p3, c3, ro3, tb3, cm3, lm3 = [], [], [], [], [], [], [], [], [], []
        t0 = time.time()
        for i in range(0, len(PX), a.batch_teacher):
            sl = slice(i, i + a.batch_teacher)
            q, t, info = teacher.solve(PX[sl], R6X[sl], iters=a.teacher_iters, n_seeds=a.teacher_seeds, hold=HX[sl],
                                       g=GX[sl], q_ref=QX[sl], w_cont=a.w_cont, cont_deg=a.cont_deg)
            Q3.append(q); T3.append(t); ok3.append(info["ok"]); jm3.append(info["jump_deg"])
            p3.append(info["pos_mm"]); c3.append(info["comp_mm"]); ro3.append(info["rot"]); tb3.append(info["table"])
            cm3.append(info["cam"]); lm3.append(info["lim_deg"])
            print(f"[extra] {min(i + a.batch_teacher, len(PX))}/{len(PX)}  ok {info['ok'].float().mean():.1%}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        EX = dict(P=PX, R6=R6X, H=HX, G=GX, Qref=QX, near=torch.ones_like(HX, dtype=torch.bool), Q=torch.cat(Q3),
                  T=torch.cat(T3), ok=torch.cat(ok3), jump=torch.cat(jm3), pos=torch.cat(p3), comp=torch.cat(c3),
                  rot=torch.cat(ro3), table=torch.cat(tb3), cam=torch.cat(cm3), lim=torch.cat(lm3))
        torch.save(EX, cacheX)
    okX = EX["ok"].cpu().numpy(); fbX = FB.cpu().numpy()
    print(f"[extra] {len(okX)} recorded states ({fbX.sum()} where the student needed the fallback): teacher solved "
          f"{okX.mean():.1%} (fallback states {okX[fbX].mean() if fbX.any() else float('nan'):.1%}); "
          f"z range {PX[:, 2].min():.2f}-{PX[:, 2].max():.2f} m (part A sampled {a.z[0]:.2f}-{a.z[1]:.2f})")
    bad = ~EX["ok"]
    if bad.any():                                       # why did the teacher reject them?
        cnt = lambda m: f"{(m & bad).float().sum() / bad.float().sum():.0%}"
        print(f"[extra] teacher 'not ok' reasons (can overlap): position >= 2 mm {cnt(EX['pos'] >= 2)}, orientation "
              f"{cnt(EX['rot'] >= 0.03)}, table {cnt(EX['table'] >= 0.005)}, camera lines {cnt(EX['cam'] >= 0.005)}, "
              f"limit margin < 3 deg {cnt(EX['lim'] < 3)} (median margin {EX['lim'][bad].median():.1f} deg)")
        rd = torch.rad2deg(EX["rot"][bad] / math.sqrt(2)).cpu().numpy()     # rot6d difference -> ~angle
        print(f"[extra] orientation error of the rejected postures: median {np.median(rd):.1f} deg, p90 "
              f"{np.percentile(rd, 90):.1f} deg, < {a.reach_rot_deg:.0f} deg {np.mean(rd < a.reach_rot_deg):.0%}")
    rot_ok = torch.rad2deg(EX["rot"] / math.sqrt(2)) < a.reach_rot_deg
    reached = (EX["pos"] < 2.0) & rot_ok & (EX["table"] < 0.005)
    EX = dict(EX)
    if a.extra_keep == "reached":
        EX["ok"] = EX["ok"] | reached
    print(f"[extra] student learns {EX['ok'].float().mean():.1%} of them (--extra_keep {a.extra_keep})")
    reps = max(1, a.extra_weight)
    E = {k: torch.cat([E[k]] + [EX[k]] * reps) for k in E}
    EXTRA_N = len(okX)
else:
    EX, EXTRA_N = None, 0

# ------------------------------------------------------------------ C. student
keep = E["ok"]
P, R6, Q, Tt, QR = E["P"][keep], E["R6"][keep], E["Q"][keep], E["T"][keep], E["Qref"][keep]
CND = torch.stack([E["H"], E["G"]], 1)[keep]
N = len(P); perm = torch.randperm(N, device=DEV); va, tr = perm[:N // 10], perm[N // 10:]
lo_s = np.where(wrap, -np.pi, lim[:, 0]); hi_s = np.where(wrap, np.pi, lim[:, 1])
net = ArmPostureDecoder(dof, lo_s, hi_s, wrap, a.tilt_max, n_cond=2).to(DEV)
if a.init:
    net.load_state_dict(torch.load(a.init, map_location=DEV)["state_dict"]); print(f"[student] init from {a.init}")
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
ang = lambda d: torch.atan2(torch.sin(d), torch.cos(d))
tcp_of = lambda i, t: P[i] - CND[i, :1] * teacher.landing_offset(R6[i], t - CND[i, 1])


def loss_of(i):
    q, t = net(P[i], R6[i], CND[i], QR[i])
    lq = (ang(q - Q[i]) ** 2).sum(1).mean()
    lt = ((t - Tt[i]) ** 2).mean()
    lp = ((enc.forward(q)[:, :3] - tcp_of(i, Tt[i])) ** 2).sum(1).mean() / 0.01 ** 2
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
        torch.save({"state_dict": net.state_dict(), "config": dict(kind="posture", arm=a.arm, dof=dof, lo=lo_s.tolist(),
                    hi=hi_s.tolist(), wrap=wrap.tolist(), tilt_max=a.tilt_max, C=C.tolist(), r6_cols=bool(cols),
                    cond=True, n=int(N), teacher_ok=float(okB.mean()), seed=a.seed, near_frac=a.near_frac,
                    w_cont=a.w_cont, cont_deg=a.cont_deg, hold_frac=a.hold_frac,
                    extra_states=list(a.extra_states), extra_n=int(EXTRA_N))}, out)
    else:
        since += 1
    if ep % 10 == 0 or since == 0:
        print(f"[student ep {ep:3d}] val {lv:.4f}  best {best:.4f}  since {since}", flush=True)
    if since >= a.patience:
        break

# ------------------------------------------------------------------ validation: student alone and the hybrid
ck = torch.load(out, map_location=DEV); net.load_state_dict(ck["state_dict"]); net.eval()
with torch.no_grad():
    q, t = net(P[va], R6[va], CND[va], QR[va])
    q = net.clamp(q)
    tp = tcp_of(va, t)
    e0 = (enc.forward(q)[:, :3] - tp).norm(dim=1) * 1000
    tgt = teacher.tilted(R6[va], t)
    for _ in range(a.refine):
        q = torch.max(torch.min(tcp_ik(enc, q, tp, tgt, iters=1), teacher.hi), teacher.lo)
    e1 = (enc.forward(q)[:, :3] - tp).norm(dim=1) * 1000
    dq = torch.rad2deg(ang(q - Q[va]).abs().amax(1)).cpu().numpy()
    js = torch.rad2deg(ang(q - QR[va]).abs().amax(1)).cpu().numpy()
    jt = torch.rad2deg(ang(Q[va] - QR[va]).abs().amax(1)).cpu().numpy()
    dt = np.degrees((t - Tt[va]).abs().cpu().numpy())
    lm = torch.rad2deg(teacher.lim_margin(q)[0]).cpu().numpy()
print(f"\n[validation] student alone: TCP error median {e0.median():.1f} mm, p90 {e0.quantile(0.9):.1f} mm | "
      f"+{a.refine} IK steps: median {e1.median():.2f} mm, p90 {e1.quantile(0.9):.2f} mm")
print(f"[validation] posture vs teacher: largest joint difference median {np.median(dq):.1f} deg, p90 "
      f"{np.percentile(dq, 90):.1f} deg | tilt vs teacher median {np.median(dt):.1f} deg, p90 {np.percentile(dt, 90):.1f} deg")
print(f"[validation] joint change from the current joints: student median {np.median(js):.1f} deg (teacher "
      f"{np.median(jt):.1f}), > 60 deg: student {np.mean(js > 60):.1%} (teacher {np.mean(jt > 60):.1%}) | joint margin "
      f"< 3 deg: {np.mean(lm < 3):.1%}")
if EX is not None:                                     # the states the student failed on before: does it now?
    k = EX["ok"]
    with torch.no_grad():
        CX = torch.stack([EX["H"], EX["G"]], 1)[k]
        q, t = net(EX["P"][k], EX["R6"][k], CX, EX["Qref"][k]); q = net.clamp(q)
        tp = EX["P"][k] - CX[:, :1] * teacher.landing_offset(EX["R6"][k], t - CX[:, 1])
        ex = ((enc.forward(q)[:, :3] - tp).norm(dim=1) * 1000).cpu().numpy()
        dx = torch.rad2deg(ang(q - EX["Q"][k]).abs().amax(1)).cpu().numpy()
    print(f"[validation] recorded states (training data, so optimistic): student alone TCP error median "
          f"{np.median(ex):.1f} mm, p90 {np.percentile(ex, 90):.1f} mm, > 5 mm (fallback) {np.mean(ex > 5):.1%} | "
          f"posture vs teacher median {np.median(dx):.1f} deg")
print(f"[done] {out}")