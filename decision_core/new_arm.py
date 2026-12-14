"""
The arm side of the cross-arm (zero-shot) evaluation: ANY arm of configs/robots.yaml under the FR3-trained vision core.
Everything arm-specific comes from the robots.yaml entry (nothing is written for one arm here):

  arm_dof, key_links {shoulder, elbow, wrist}       joints = the first arm_dof joints of the arm (model order),
                                                    elbow-up test / table clearance of the start pose
  gripper.prefix        (default grip_)             gripper bodies / actuator
  gripper.finger_bodies (default: *left_pad / *right_pad)   finger distance -> Franka-equivalent finger value
  gripper.open_ctrl     (low | high, default low)   which end of the gripper actuator's ctrlrange is open
  ik_seed               (optional, arm_dof values)  first IK seed when mapping the FR3 start pose (default: 0)
  branch_joints         (optional, joint indices)   joints whose sign must not change while running (branch lock);
                                                    absent = no lock

Pipeline per control step (as scripts/eval_pp_ur5e.py --encoder posture_dict, the protocol's UR5e set-up):
  arm joints --posture dictionary (Stage 2, contrastive)--> FR3 pose --FR3 FK + W_FR3--> latent      (arm history)
  finger distance -> Franka-equivalent finger value (half the gap, 0..0.04 m)                       (finger history)
  core latent --virtual FR3 reads it (inverse decode)--> TCP intent --(anchor blend)--> the arm's IK   (action)
  gripper logit -> gripper open / closed
Nothing here is trained; the decision core and the image encoder are the FR3 ones, unchanged.
"""
import os
import re
import sys

import mujoco
import numpy as np
import torch
import torch.nn as nn

R = os.path.expanduser("~/cross_embody")
for _p in (R, os.path.join(R, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PREFIX, MOUNT, TCP_SITE = "arm_", "arm_mount", "arm_tcp_site"      # as build_scene_arm.py
ALIASES = {"ur5e": "ur5e_menagerie"}


def robot_entry(name):
    return ALIASES.get(name, name)


def scene_flags(cfg):
    """gen_vision_data.Scene flags for the scene of build_scene_arm.py"""
    gp = (cfg.get("gripper") or {}).get("prefix", "grip_")
    return ["--scene_module", "build_scene_arm", "--robot_root", MOUNT,
            "--arm_joint_regex", rf"{PREFIX}(?!{re.escape(gp)}).*", "--finger_joint_regex", rf"{PREFIX}{re.escape(gp)}.*",
            "--ee_site", TCP_SITE]


def add_args(ap):
    ap.add_argument("--robot", default="fr3",
                    help="fr3, or a robots.yaml entry (e.g. ur5e_menagerie; 'ur5e' = ur5e_menagerie): zero-shot "
                         "cross-arm run, the arm in the same scene (cameras, table, cube, tape)")
    ap.add_argument("--arm_dir", default="",
                    help="folder of an arm made by scripts/add_arm.sh (checkpoints/arms/<arm><tag>): encoder.pt (Stage 2) "
                         "and decoder.pt (Stage 2b, used if present). Overrides --posture_ckpt / --arm_decoder")
    ap.add_argument("--posture_ckpt", default="",
                    help="Stage 2 posture-aware contrastive alignment of that arm (train_stage2_posture.py); "
                         "default checkpoints/stage2_posture_<entry>_clean.pt")
    ap.add_argument("--refine", type=int, default=5, help="TCP-IK steps after the learned FR3 pose")
    ap.add_argument("--arm_kp", type=float, default=900.0, help="joint tracker gains of the new arm")
    ap.add_argument("--arm_kd", type=float, default=60.0)
    ap.add_argument("--ik_limits", choices=["off", "on"], default="off",
                    help="on = joint-limit-aware IK (projected: clamp to the arm's limits after every IK iteration, so a "
                         "redundant arm uses its null space instead of asking for a joint beyond its limit); start poses "
                         "beyond the limits are rejected. off = v1 behaviour (IK unconstrained)")
    ap.add_argument("--ik_iters", type=int, default=10, help="--ik_limits on: projected IK iterations per control step")
    ap.add_argument("--tilt_max", type=float, default=0.0,
                    help="v2 control layer [deg]: if the requested TCP pose is out of this arm's reach within its joint "
                         "limits, tilt the gripper about its FINGER axis (same two cube faces, pads stay parallel to them) "
                         "by the smallest angle (steps of --tilt_step) up to this that reaches the position. 0 = off (v1). "
                         "Implies --ik_limits on")
    ap.add_argument("--tilt_step", type=float, default=5.0)
    ap.add_argument("--place_comp", choices=["off", "on", "keep"], default="off",
                    help="v2.1, with --tilt_max: while the cube is held and the final approach to the place point is "
                         "active, (1) search the tilt from 0 every step (smallest tilt that reaches, i.e. as upright as "
                         "this arm can), and (2) shift the TCP target against the landing offset of a cube released at "
                         "that tilt (it lands on its lowest edge and falls flat about it). "
                         "keep (main): place with the SAME tilt the cube was grasped with -- the cube was grasped lying "
                         "flat, so only then is it flat again at release; if that tilt does not reach, the nearest one "
                         "that does, with the TCP target shifted against the landing offset of the DIFFERENCE "
                         "(release tilt - grasp tilt); the core's position = where the cube should land")
    ap.add_argument("--tilt_feedback", choices=["intent", "actual"], default="intent",
                    help="what the decision core is told about a tilted gripper: intent = the arm state with the control "
                         "layer's own tilt removed (the tilt is an execution detail of this arm, the core sees the "
                         "orientation it asked for); actual = the true orientation (ablation)")
    ap.add_argument("--tilt_tol_mm", type=float, default=2.0, help="position residual that counts as reached")
    ap.add_argument("--arm_decoder", default="",
                    help="Stage 2b decoder of this arm (scripts/train_arm_decoder.py): the learned decoder proposes joints "
                         "+ tilt for the intent, then --dec_refine limit-aware IK steps make the position exact (hybrid). "
                         "Empty = not used (v1 / v2 behaviour unchanged)")
    ap.add_argument("--dump_states", default="",
                    help="control-layer DAgger: save the posture decoder's inputs (intent, holding, grasp tilt, current "
                         "joints) of every step where it needed the fallback, plus --dump_frac of the other steps, to this "
                         ".pt file (train_arm_posture_decoder.py --extra_states relabels them with the arm's teacher)")
    ap.add_argument("--dump_frac", type=float, default=0.05)
    ap.add_argument("--start_relax", action="store_true",
                    help="no start pose reproduces the FR3 start TCP pose: reach its position with the closest orientation")
    ap.add_argument("--start_relax_up", type=float, default=-0.05,
                    help="--start_relax: min elbow height above the shoulder-wrist midpoint (m); arm stretched upward -> ~0")
    ap.add_argument("--stuck_mm", type=float, default=5.0,
                    help="posture decoder: if its posture leaves the TCP more than this far from the intent (e.g. a joint "
                         "pressed on its limit), search the tilt (the decoder's range, --tilt_step) with limit-aware IK "
                         "from the decoder's AND the current joints, keep the closest; 0 = off")
    ap.add_argument("--hold_tilt", choices=["decoder", "grasp"], default="decoder",
                    help="posture decoder while HOLDING the cube: decoder = its own release tilt + landing compensation; "
                         "grasp = keep the tilt the cube was grasped with (cube stays level, no compensation needed)")
    ap.add_argument("--dec_refine", type=int, default=5)
    ap.add_argument("--latent_posture", choices=["aligned", "nominal"], default="aligned",
                    help="DIAGNOSTIC. aligned: the FR3 pose behind the latent comes from the Stage 2 posture dictionary "
                         "(this arm's elbow/wrist mapped onto the FR3). nominal: the FR3 pose is plain FR3 IK of the TCP "
                         "from the FR3 home pose -- the core sees only WHERE the gripper is, never this arm's posture")
    ap.add_argument("--arm_debug", type=int, default=0,
                    help="DIAGNOSTIC: every N control steps print the arm's joints vs their limits, the IK residual of "
                         "the requested TCP target and whether the branch lock cut the step (0 = off)")
    ap.add_argument("--branch", choices=["config", "free"], default="config",
                    help="config = lock the signs of robots.yaml branch_joints (if given); free = no lock")


class PostureDict(nn.Module):
    """same network as train_stage2_posture.py: new-arm features -> FR3 joint angles in the FR3 limits"""
    def __init__(self, d_in):
        super().__init__()
        self.register_buffer("lo", torch.zeros(7)); self.register_buffer("hi", torch.ones(7))
        self.net = nn.Sequential(nn.Linear(d_in, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                 nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 7))

    def forward(self, x):
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.net(x))


def _name(m, t, i):
    return mujoco.mj_id2name(m, t, i) or ""


def _subtree(m, root):
    out = {root}
    for b in range(m.nbody):
        p = b
        while p > 0:
            p = m.body_parentid[p]
            if p == root:
                out.add(b); break
    return out


class NewArm:
    def __init__(self, sc, fk, emb, args, dev, control_hz, sim_hz, half):
        import yaml
        import train_stage2_align as TA
        from fk_encoder.fk_encoder import FKEncoder
        from decision_core.model import tcp_ik
        from decision_core.swivel import swivel
        from joint_tracker import JointTracker, UR5E_TAU
        self.name = robot_entry(args.robot)
        if args.arm_dir:
            ad = args.arm_dir if os.path.isabs(args.arm_dir) else os.path.join(R, args.arm_dir)
            args.posture_ckpt = os.path.join(ad, "encoder.pt")
            if os.path.exists(os.path.join(ad, "decoder.pt")):
                args.arm_decoder = os.path.join(ad, "decoder.pt")
            print(f"[{self.name}] arm folder {args.arm_dir}: encoder.pt"
                  + (" + decoder.pt" if args.arm_decoder else " (no decoder.pt -> IK decoder)"))
        self.cfg = cfg = yaml.safe_load(open(TA.ROBOTS_YAML))[self.name]
        self.sc, self.m, self.d = sc, sc.m, sc.d
        self.fk, self.emb, self.a, self.dev = fk, emb, args, dev
        self.tcp_ik, self.swivel = tcp_ik, swivel
        self.hz, self.sim_hz, self.half = control_hz, sim_hz, half
        m, d = self.m, self.d
        dof = int(cfg["arm_dof"])
        gp = PREFIX + (cfg.get("gripper") or {}).get("prefix", "grip_")
        gcfg = cfg.get("gripper") or {}

        # ---- joints / actuators / bodies, all from the arm subtree and robots.yaml
        sub = _subtree(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, MOUNT))
        arm_j = [j for j in range(m.njnt) if m.jnt_bodyid[j] in sub and not _name(m, mujoco.mjtObj.mjOBJ_JOINT, j).startswith(gp)
                 and int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
        if len(arm_j) < dof:
            raise SystemExit(f"[{self.name}] found {len(arm_j)} arm joints, robots.yaml arm_dof = {dof}")
        arm_j = arm_j[:dof]
        self.joint_names = [_name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in arm_j]
        self.qadr = np.array([m.jnt_qposadr[j] for j in arm_j]); self.vadr = np.array([m.jnt_dofadr[j] for j in arm_j])
        self.arm_acts = [i for i in range(m.nu) if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT)
                         and m.actuator_trnid[i, 0] in arm_j]
        g_acts = [i for i in range(m.nu) if _name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i).startswith(gp)]
        if not g_acts:
            raise SystemExit(f"[{self.name}] no gripper actuator with prefix {gp}")
        self.g_act = g_acts[0]
        lo_c, hi_c = m.actuator_ctrlrange[self.g_act]
        self.G_OPEN, self.G_CLOSED = (lo_c, hi_c) if gcfg.get("open_ctrl", "low") == "low" else (hi_c, lo_c)
        fb = gcfg.get("finger_bodies")
        if fb:
            self.pads = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, gp + n) for n in fb]
        else:
            self.pads = [i for i in range(m.nbody) if re.search(r"(left|right)_pad$", _name(m, mujoco.mjtObj.mjOBJ_BODY, i))
                         and _name(m, mujoco.mjtObj.mjOBJ_BODY, i).startswith(gp)]
        if len(self.pads) != 2 or min(self.pads) < 0:
            raise SystemExit(f"[{self.name}] two finger bodies needed (robots.yaml gripper.finger_bodies)")
        kl = cfg["key_links"]
        b = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, PREFIX + n)
        self.b_sh, self.b_el, self.b_wr = b(kl["shoulder"]), b(kl["elbow"]), b(kl["wrist"])
        if min(self.b_sh, self.b_el, self.b_wr) < 0:
            raise SystemExit(f"[{self.name}] key_links bodies not found: {kl}")
        self.arm_links = [i for i in _subtree(m, self.b_sh) if not _name(m, mujoco.mjtObj.mjOBJ_BODY, i).startswith(gp)]
        self.branch_j = list(cfg.get("branch_joints") or []) if args.branch == "config" else []
        print(f"[{self.name}] joints {self.joint_names} | gripper actuator {_name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, self.g_act)}"
              f" open={self.G_OPEN:g} closed={self.G_CLOSED:g} | branch lock on joints {self.branch_j or 'none'}")

        tau = np.asarray(cfg.get("tau_max", UR5E_TAU), np.float64)       # torque limits of the joint tracker
        self.trk = JointTracker(m, self.qadr, self.vadr, tau, actuator_ids=self.arm_acts, kp=args.arm_kp, kd=args.arm_kd)
        self.enc_u = FKEncoder(self.name, TA.ROBOTS_YAML, project_root=R, device=dev)
        TA.setup_target(self.name, self.enc_u)
        self.vstep = np.asarray(TA.TGT_VEL_LIMIT, np.float64).reshape(-1) / control_hz
        self.lim_f = torch.tensor(TA.FR3_JOINT_LIMITS, dtype=torch.float32, device=dev)
        lim_u = np.asarray(TA.TGT_JOINT_LIMITS, np.float64).reshape(dof, 2)
        self.lim_u = lim_u
        mrg = np.radians(1.0)                                   # stay 1 deg inside the limits
        lt = np.stack([lim_u[:, 0] + mrg, lim_u[:, 1] - mrg], 1)
        w = getattr(TA, "TGT_WRAP", None)
        self.wrap = np.zeros(dof, bool) if w is None else np.asarray(w, bool).reshape(-1)[:dof]
        lt[self.wrap] = [-1e6, 1e6]                             # continuous joints (UR5e): no limit to clamp to
        self.lim_t = torch.tensor(lt, dtype=torch.float32, device=dev)
        self.k_dbg = 0
        seed = cfg.get("ik_seed")
        if seed is None:
            print(f"[{self.name}] WARNING: no ik_seed in robots.yaml -> IK seed = middle of the joint ranges")
        self.seed0 = torch.tensor(np.asarray([seed if seed is not None else np.clip(lim_u.mean(1), -np.pi, np.pi)],
                                             np.float32), dtype=torch.float32, device=dev)

        p = args.posture_ckpt or f"checkpoints/stage2_posture_{self.name}_clean.pt"
        p = p if os.path.isabs(p) else os.path.join(R, p)
        ck = torch.load(p, map_location=dev, weights_only=False)
        self.pdict = PostureDict(ck["config"]["d_in"]).to(dev)
        self.pdict.load_state_dict(ck["state_dict"]); self.pdict.eval()
        print(f"[{self.name}] posture dictionary {p} (+{args.refine} IK steps), joint tracker kp {args.arm_kp} kd {args.arm_kd}")

        # TCP of the physics model == TCP of the FK encoder?
        q = self.seed0[0].cpu().numpy().astype(np.float64); d.qpos[self.qadr] = q; mujoco.mj_kinematics(m, d)
        p_fk = self.enc_u.forward(self.seed0)[0, :3].cpu().numpy()
        err = (p_fk - d.site_xpos[sc.ee]) * 1000
        print(f"[{self.name}] TCP check (FK encoder - physics): {np.round(err, 2)} mm"
              + ("   <-- WARNING: > 2 mm, the scene's arm is not the encoder's" if np.linalg.norm(err) > 2 else ""))

        # gripper: finger distance closed (nothing in it) and open -> Franka-equivalent finger value
        o_adr = sc.cube.qadr
        mujoco.mj_resetData(m, d); d.qpos[:] = sc.qpos_init; d.qpos[self.qadr] = q
        d.qpos[o_adr:o_adr + 3] = [2, 2, 0.025]
        self._settle(self.G_CLOSED); self.d_closed = self.pad_dist()
        self._settle(self.G_OPEN); self.d_open = self.pad_dist()
        print(f"[{self.name}] finger distance closed {self.d_closed * 1000:.1f} mm, open {self.d_open * 1000:.1f} mm")
        mujoco.mj_resetData(m, d); d.qpos[:] = sc.qpos_init

        # FR3 start poses (same sampler as the FR3 evaluation), mapped to the new arm by IK on the TCP
        from build_scene import build_model as build_fr3
        from generate_fr3_expert_data import resolve_joint_and_actuator_ids
        self.mf = build_fr3(); self.dfr = mujoco.MjData(self.mf)
        self.fj = resolve_joint_and_actuator_ids(self.mf)[0]
        # finger axis of a requested TCP orientation: FR3 convention R_enc = R_phys C (R_phys: z approach, y finger
        # axis = the Franka hand's own axes), measured once on the FR3 model, as in scripts/calib_ee_rotation.py
        if args.tilt_max > 0 or args.arm_decoder:
            args.ik_limits = "on"
            qf = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785])
            df_ = mujoco.MjData(self.mf); df_.qpos[[self.mf.jnt_qposadr[j] for j in self.fj]] = qf
            mujoco.mj_kinematics(self.mf, df_)
            Rh = df_.xmat[mujoco.mj_name2id(self.mf, mujoco.mjtObj.mjOBJ_BODY, "hand_hand")].reshape(3, 3)
            r6 = self.fk.forward(torch.tensor(qf[None], dtype=torch.float32, device=dev))[0, 3:9].detach().cpu().numpy()
            Re = self._r6_to_R(r6)
            self.C = Rh.T @ Re
            self.r6_cols = np.allclose(np.r_[Re[:, 0], Re[:, 1]], r6, atol=1e-4)    # [col0, col1] or row-major
            self.tilt = 0.0
            print(f"[{self.name}] v2 control layer: tilt about the finger axis up to {args.tilt_max:.0f} deg "
                  f"(step {args.tilt_step:.0f}), joint-limit-aware IK")
        self.dec = None
        self.dec_cond = False
        self.dec_kind = None
        if args.arm_decoder:
            from decision_core.arm_teacher import ArmDecoder, ArmPostureDecoder
            pth = args.arm_decoder if os.path.isabs(args.arm_decoder) else os.path.join(R, args.arm_decoder)
            ckd = torch.load(pth, map_location=dev, weights_only=False); cd = ckd["config"]
            assert cd["arm"] == self.name, f"decoder of {cd['arm']}, arm is {self.name}"
            self.dec_cond = bool(cd.get("cond", False))            # v2: also knows holding + grasp tilt (placing)
            self.dec_kind = cd.get("kind", "tilt")
            if self.dec_kind == "posture":                         # v3: the decoder alone decides the posture
                self.dec = ArmPostureDecoder(cd["dof"], cd["lo"], cd["hi"], cd["wrap"], cd["tilt_max"], n_cond=2).to(dev)
            else:
                self.dec = ArmDecoder(cd["dof"], cd["lo"], cd["hi"], cd["wrap"], cd["tilt_max"],
                                      n_cond=2 if self.dec_cond else 0).to(dev)
            self.dec.load_state_dict(ckd["state_dict"]); self.dec.eval()
            if args.tilt_max <= 0:                       # the decoder's tilt range = the control layer's
                args.tilt_max = float(cd["tilt_max"])
            print(f"[{self.name}] Stage 2b {self.dec_kind} decoder {args.arm_decoder} (+{args.dec_refine} limit-aware IK steps), "
                  f"teacher solved {cd.get('teacher_ok', float('nan')):.0%} of its intents")
        oj = mujoco.mj_name2id(self.mf, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")
        self.o_adr_f = self.mf.jnt_qposadr[oj] if oj >= 0 else None
        self.branch = None
        self.qf = None
        self.n_flip = 0
        self.ctx = {"closed": False, "alpha": 0.0}          # set by the caller each step (gripper / anchor phase)
        self.cube_half = float(half)
        self.last_comp = 0.0

    # ------------------------------------------------------------------ gripper
    def _settle(self, ctrl):
        m, d = self.m, self.d
        d.ctrl[self.g_act] = ctrl
        for _ in range(int(1.0 * self.sim_hz)):
            d.qfrc_applied[:] = 0
            d.qfrc_applied[self.vadr] = d.qfrc_bias[self.vadr]
            mujoco.mj_step(m, d)

    def pad_dist(self):
        return float(np.linalg.norm(self.d.xpos[self.pads[0]] - self.d.xpos[self.pads[1]]))

    def finger(self):
        return float(np.clip((self.pad_dist() - self.d_closed) / 2, 0.0, 0.04))

    def set_grip(self, closed):
        self.d.ctrl[self.g_act] = self.G_CLOSED if closed else self.G_OPEN

    # ------------------------------------------------------------------ encoder / decoder
    def _fk_intent(self, qt):
        """FK features of the arm as the DECISION layer should see them: with --tilt_max and --tilt_feedback intent the
        control layer's own tilt about the finger axis is taken out of the TCP orientation (position, elbow and wrist
        key vectors stay as measured)"""
        fu = self.enc_u.forward(qt)
        if (self.a.tilt_max > 0 or getattr(self, "dec", None) is not None) and self.a.tilt_feedback == "intent" \
                and getattr(self, "tilt", 0.0) != 0.0:
            fu = fu.clone()
            fu[:, 3:9] = self._tilted(fu[:, 3:9], -self.tilt)
        cv = getattr(self, "comp_vec", None)
        if cv is not None and np.any(cv != 0):                  # placing with landing compensation: the core is told
            fu = fu.clone()                                      # where the cube will land, not the shifted TCP
            fu[:, :3] = fu[:, :3] + torch.tensor(cv[None], dtype=fu.dtype, device=fu.device)
        return fu

    def z(self, qt):
        """arm joints (1, dof) -> shared latent (D,), via the FR3 pose of the posture dictionary"""
        fu = self._fk_intent(qt)
        lo, hi = self.lim_f[:, 0], self.lim_f[:, 1]
        if self.a.latent_posture == "nominal":
            q0 = self.qf if self.qf is not None else torch.tensor(
                [[0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785]], dtype=fu.dtype, device=fu.device)
            qf = q0
            for _ in range(20):
                qf = torch.max(torch.min(self.tcp_ik(self.fk, qf, fu[:, :3], fu[:, 3:9], iters=1), hi), lo)
            self.qf = qf
            return self.emb(self.fk.forward(qf)[:, :18])[0]
        psi = self.swivel(self.enc_u, qt)
        x = torch.cat([fu[:, :18], torch.sin(psi)[:, None], torch.cos(psi)[:, None]], 1)
        qf = torch.max(torch.min(self.pdict(x), hi), lo)
        if self.a.refine > 0:
            qf = torch.max(torch.min(self.tcp_ik(self.fk, qf, fu[:, :3], fu[:, 3:9], iters=self.a.refine), hi), lo)
        self.qf = qf
        return self.emb(self.fk.forward(qf)[:, :18])[0]

    def tcp(self, qt):
        return self._fk_intent(qt)

    def read(self, out, qt):
        """the virtual FR3 reads the core's latent -> TCP intent (1, >=9)"""
        from decision_core.model import inverse_decode
        lo, hi = self.lim_f[:, 0], self.lim_f[:, 1]
        fu = self._fk_intent(qt)
        q0 = self.qf if self.qf is not None else self.lim_f.mean(1)[None]
        q0 = torch.max(torch.min(self.tcp_ik(self.fk, q0, fu[:, :3], fu[:, 3:9]), hi), lo)
        q_read = inverse_decode(out[None], q0, self.fk, self.emb, lo=lo, hi=hi)
        return self.fk.forward(q_read)

    @staticmethod
    def _r6_to_R(r6):
        cands = [(r6[:3], r6[3:6]), (r6[0::2], r6[1::2])]
        x, y = min(cands, key=lambda c: abs(np.linalg.norm(c[0]) - 1) + abs(np.linalg.norm(c[1]) - 1) + abs(c[0] @ c[1]))
        x = x / np.linalg.norm(x); y = y - x * (x @ y); y = y / np.linalg.norm(y)
        return np.stack([x, y, np.cross(x, y)], 1)

    def _R_to_r6(self, Rm):
        return np.r_[Rm[:, 0], Rm[:, 1]] if self.r6_cols else Rm[:, :2].reshape(-1)

    def _off_down(self, rot_t):
        """angle [deg] between the requested approach axis and straight down (FR3 convention R_enc = R_phys C)"""
        if not hasattr(self, "C"):
            return float("nan")
        Re = self._r6_to_R(rot_t[0].detach().cpu().numpy())
        z = (Re @ self.C.T)[:, 2]
        return float(np.degrees(np.arccos(np.clip(-z[2], -1, 1))))

    def _tilted(self, rot_t, deg):
        """the requested orientation turned by deg about its finger axis (world frame)"""
        Re = self._r6_to_R(rot_t[0].detach().cpu().numpy())
        ax = Re @ self.C.T[:, 1]                                 # finger axis in the world (R_phys = R_enc C^T)
        ax = ax / np.linalg.norm(ax); t = np.radians(deg)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Rr = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
        return torch.tensor(self._R_to_r6(Rr @ Re)[None], dtype=rot_t.dtype, device=rot_t.device)

    def _landing_offset(self, rot_t, deg):
        """horizontal offset [m] (world) of where a cube held centred in the gripper, tilted by deg about the finger
        axis, comes to rest when released low: it lands on its lowest bottom edge and falls flat about it"""
        if deg == 0:
            return np.zeros(3)
        Re = self._r6_to_R(rot_t[0].detach().cpu().numpy())
        ax = Re @ self.C.T[:, 1]; ax = ax / np.linalg.norm(ax); t = np.radians(deg)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Rr = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
        h = self.cube_half
        Rp = Re @ self.C.T                                       # gripper frame = cube faces (intended, upright)
        corners = [Rr @ (Rp @ np.array([sx * h, sy * h, 0.0]) + np.array([0, 0, -h]))
                   for sx in (-1, 1) for sy in (-1, 1)]          # bottom-face corners, rotated about the cube centre
        low = sorted(corners, key=lambda c: c[2])[:2]           # the edge it lands on = the two lowest corners
        e = np.mean(low, 0); e[2] = 0.0                          # (same geometry as ArmTeacher.landing_offset;
                                                                 #  a single lowest corner gave ~10 mm for any tilt)
        n = np.linalg.norm(e)
        return e - h * e / n if n > 1e-9 else np.zeros(3)

    def _ik_tilt(self, qt, pos_t, rot_t):
        """smallest tilt (multiples of tilt_step, both signs) whose limit-aware IK reaches the position;
        starts from the previous step's tilt and moves it back towards 0 whenever possible"""
        st, tmax = self.a.tilt_step, self.a.tilt_max
        closed = self._update_grasp_tilt()
        dec_hold = getattr(self, "dec_hold", False)              # Stage 2b decoder chose the release tilt (self.tilt)
        placing = (self.a.place_comp in ("on", "keep") or dec_hold) and closed and self.ctx.get("alpha", 0.0) > 0
        keep = placing and (self.a.place_comp == "keep" or dec_hold)
        if keep and not dec_hold:
            self.tilt = self.grasp_tilt
        self.last_comp = 0.0
        self.comp_vec = np.zeros(3)

        g0 = self.grasp_tilt if (closed and self.grasp_tilt is not None) else 0.0

        def target(th):
            # placing: aim so that the cube LANDS on the target. The cube was grasped lying flat, so in the hand it sits
            # at -grasp_tilt; at a release tilt th it is tilted by (th - grasp_tilt) in the world -> that landing offset
            if not placing or th == g0:
                return pos_t
            off = self._landing_offset(rot_t, th - g0)
            return pos_t - torch.tensor(off[None], dtype=pos_t.dtype, device=pos_t.device)
        prev = self.tilt if (keep or not placing) else 0.0       # on: upright first; keep: grasp tilt; decoder: its tilt
        order = [prev - np.sign(prev) * st] if (prev != 0 and not keep) else []
        order += [prev]
        k = 1
        while len(order) < 2 * tmax / st + 3:
            for c in (prev + k * st, prev - k * st):
                if abs(c) <= tmax + 1e-6:
                    order.append(c)
            k += 1
            if k * st > 2 * tmax:
                break
        best = None
        for th in order:                     # joint limits are enforced by the projected IK: a tilt the wrist cannot
            p_th = target(th)                # take does not reach the target and the next candidate is tried
            q = self._ik(qt, p_th, self._tilted(rot_t, th) if th != 0 else rot_t)
            r = float((self.enc_u.forward(q)[0, :3] - p_th[0]).norm()) * 1000
            if r < self.a.tilt_tol_mm:
                best = (q, r, th); break
            if best is None or r < best[1]:
                best = (q, r, th)
        self.tilt = float(best[2])
        self.tilt_used = self.tilt
        if placing and self.tilt != g0:
            self.comp_vec = self._landing_offset(rot_t, self.tilt - g0)
            self.last_comp = float(np.linalg.norm(self.comp_vec)) * 1000
        return best[0]

    def _update_grasp_tilt(self):
        """record the tilt the cube was grasped with (the tilt actually used when the gripper closed)"""
        closed = bool(self.ctx.get("closed"))
        if not closed:
            self.grasp_tilt = None
        elif getattr(self, "grasp_tilt", None) is None:
            self.grasp_tilt = float(getattr(self, "tilt_used", 0.0))
        return closed

    def _ik(self, q0, pos_t, rot_t, iters=None, margin_deg=0.0):
        if self.a.ik_limits == "off" and margin_deg <= 0:
            return self.tcp_ik(self.enc_u, q0, pos_t, rot_t) if iters is None else \
                self.tcp_ik(self.enc_u, q0, pos_t, rot_t, iters=iters)
        lo, hi = self.lim_t[:, 0], self.lim_t[:, 1]
        if margin_deg > 0:                                    # keep limited joints this far inside their limits
            mg = torch.where(hi - lo < 1e5, torch.full_like(lo, np.radians(margin_deg)), torch.zeros_like(lo))
            lo, hi = lo + mg, hi - mg
        q = torch.max(torch.min(q0, hi), lo)
        for _ in range(iters or self.a.ik_iters):             # projected Gauss-Newton: step, then back inside
            q = torch.max(torch.min(self.tcp_ik(self.enc_u, q, pos_t, rot_t, iters=1), hi), lo)
        return q

    def _ik_decoder(self, qt, pos_t, rot_t):
        """hybrid: the learned decoder says HOW this arm realises the intent (its tilt about the finger axis; its
        posture is used for the start pose), limit-aware IK from the CURRENT joints makes the position exact.
        If that IK cannot reach, the tilt search of the v2 control layer runs from the current joints, starting at the
        decoder's tilt -- the arm never jumps to another posture while moving (no 100+ deg joint swings)."""
        closed = self._update_grasp_tilt()
        with torch.no_grad():
            if self.dec_cond:
                h = torch.tensor([[1.0 if closed else 0.0, np.radians(self.grasp_tilt or 0.0) if closed else 0.0]],
                                 dtype=pos_t.dtype, device=pos_t.device)
                _, t = self.dec(pos_t, rot_t, h)
            else:
                _, t = self.dec(pos_t, rot_t)
        self.dec_hold = bool(self.dec_cond and closed)
        st = self.a.tilt_step
        t_dec = float(np.degrees(t[0].item()))
        self.tilt = float(np.clip(st * round(t_dec / st), -self.a.tilt_max, self.a.tilt_max))
        self.dec_src = f"current, decoder tilt {t_dec:+.0f}"
        return self._ik_tilt(qt, pos_t, rot_t)

    def _dump(self, pos_t, rot_t, closed, g0, qt, r0, fb):
        if not hasattr(self, "_dump_rows"):
            import atexit
            self._dump_rows = []
            atexit.register(self._dump_save)
        self._dump_rows.append(dict(P=pos_t[0].detach().cpu(), R6=rot_t[0].detach().cpu(), H=float(closed),
                                    G=float(np.radians(g0)) if closed else 0.0, Qref=qt[0].detach().cpu(),
                                    res=float(r0), fb=fb))

    def _dump_save(self):
        rows = getattr(self, "_dump_rows", [])
        if not rows:
            return
        out = {k: torch.stack([r[k] for r in rows]) if torch.is_tensor(rows[0][k]) else torch.tensor([r[k] for r in rows])
               for k in rows[0]}
        out["arm"] = self.a.robot
        torch.save(out, self.a.dump_states)
        print(f"[dump] {len(rows)} decoder states ({int(out['fb'].sum())} fallback) -> {self.a.dump_states}")

    def _ik_posture(self, qt, pos_t, rot_t):
        """Stage 2b v3: the arm's posture decoder alone decides how the intent is realised from the current joints
        (posture / branch, tilt, landing compensation while holding); a few limit-aware IK steps make the TCP exact.
        No tilt search, no IK from the current joints, no branch lock: the posture is the decoder's."""
        closed = self._update_grasp_tilt()
        g0 = self.grasp_tilt if (closed and self.grasp_tilt is not None) else 0.0
        h = torch.tensor([[1.0 if closed else 0.0, np.radians(g0) if closed else 0.0]], dtype=pos_t.dtype,
                         device=pos_t.device)
        with torch.no_grad():
            q_dec, t = self.dec(pos_t, rot_t, h, qt)
            q_dec = self.dec.clamp(q_dec)
        th = float(np.degrees(t[0].item()))
        if closed and self.a.hold_tilt == "grasp":            # carry / set down level: the grasp tilt, the decoder's posture
            th = g0
        self.comp_vec = np.zeros(3); self.last_comp = 0.0
        p_tcp = pos_t
        if closed and abs(th - g0) > 0.1:            # holding: the intent is where the CUBE lands
            self.comp_vec = self._landing_offset(rot_t, th - g0)
            self.last_comp = float(np.linalg.norm(self.comp_vec)) * 1000
            p_tcp = pos_t - torch.tensor(self.comp_vec[None], dtype=pos_t.dtype, device=pos_t.device)
        q = self._ik(q_dec, p_tcp, self._tilted(rot_t, th) if abs(th) > 0.1 else rot_t, iters=self.a.dec_refine,
                     margin_deg=2.0)                          # the teacher's hard margin: never pressed on a limit
        res = lambda q_, p_: float((self.enc_u.forward(q_)[0, :3] - p_[0]).norm()) * 1000
        r0 = res(q, p_tcp)
        fb = ""
        if self.a.stuck_mm > 0 and r0 > self.a.stuck_mm:    # the student's posture cannot reach the intent: fall back to
            best = (r0, q, th, p_tcp)                        # a tilt search (what the teacher optimises), nearest tilt first
            st, tmax = self.a.tilt_step, max(self.a.tilt_max, 1e-6)
            ref = g0 if closed else float(getattr(self, "tilt", 0.0))   # holding: as level as possible (the grasp
            cands = sorted({float(np.clip(st * round(c / st), -tmax, tmax))    # tilt, least landing offset); else
                            for c in np.arange(-tmax, tmax + 1e-6, st)},       # the tilt of the last step (continuity)
                           key=lambda c: (abs(c - ref), c))
            for th2 in cands:
                p2 = pos_t
                if closed and abs(th2 - g0) > 0.1:
                    p2 = pos_t - torch.tensor(self._landing_offset(rot_t, th2 - g0)[None], dtype=pos_t.dtype,
                                              device=pos_t.device)
                r6 = self._tilted(rot_t, th2) if abs(th2) > 0.1 else rot_t
                for q0 in (q_dec, qt):
                    q2 = self._ik(q0, p2, r6, iters=20, margin_deg=2.0)
                    r2 = res(q2, p2)
                    if r2 < best[0]:
                        best = (r2, q2, th2, p2)
                if best[0] < self.a.tilt_tol_mm:
                    break
            r1, q, th_new, p_tcp = best
            fb = f", FALLBACK {r0:.0f}->{r1:.0f} mm tilt {th:+.0f}->{th_new:+.0f}"
            self.n_fallback = getattr(self, "n_fallback", 0) + 1
            th = th_new
            self.comp_vec = np.zeros(3); self.last_comp = 0.0
            if closed and abs(th - g0) > 0.1:
                self.comp_vec = self._landing_offset(rot_t, th - g0)
                self.last_comp = float(np.linalg.norm(self.comp_vec)) * 1000
        if self.wrap.any():                                   # continuous joints (UR5e): the decoder answers in
            wm = torch.tensor(self.wrap, device=q.device)[None]  # [-pi, pi]; the arm may sit beyond pi -> take the
            d = q - qt                                        # same angle nearest to the current joint, never a
            q = torch.where(wm, qt + torch.atan2(torch.sin(d), torch.cos(d)), q)   # 360 deg spin
        if self.a.dump_states and (fb or np.random.rand() < self.a.dump_frac):
            self._dump(pos_t, rot_t, closed, g0, qt, r0, bool(fb))
        self.tilt = th; self.tilt_used = th
        self.dec_src = f"posture decoder, tilt {th:+.0f} (grasp {g0:+.0f}, hold {int(closed)}){fb}"
        return q

    def ik(self, qt, pos_t, rot_t):
        if self.dec is not None and self.dec_kind == "posture":
            q_tgt = self._ik_posture(qt, pos_t, rot_t)
        elif self.dec is not None:
            q_tgt = self._ik_decoder(qt, pos_t, rot_t)
        else:
            q_tgt = self._ik_tilt(qt, pos_t, rot_t) if self.a.tilt_max > 0 else self._ik(qt, pos_t, rot_t)
        q_ik = q_tgt
        cut = False
        if self.branch_j and self.branch is not None and self.dec_kind != "posture":
            same = lambda q: all(torch.sign(q[0, j]) == self.branch[k] for k, j in enumerate(self.branch_j))
            if not same(q_tgt):                       # no branch flip: move only part of the way
                self.n_flip += 1
                for frac in (0.5, 0.25, 0.1, 0.0):
                    q_try = qt + frac * (q_tgt - qt)
                    if same(q_try):
                        q_tgt = q_try; break
                cut = True
        if self.a.arm_debug > 0:
            self.k_dbg += 1
            if self.k_dbg % self.a.arm_debug == 0:
                f = self.enc_u.forward(q_ik)
                res_p = float((f[0, :3] - pos_t[0]).norm()) * 1000
                res_r = float((f[0, 3:9] - rot_t[0]).norm())
                q = qt[0].cpu().numpy(); qi = q_ik[0].cpu().numpy(); lo, hi = self.lim_u[:, 0], self.lim_u[:, 1]
                marg = np.degrees(np.minimum(q - lo, hi - q))
                over = [j + 1 for j in range(len(qi)) if qi[j] < lo[j] or qi[j] > hi[j]]
                lat = "-"
                if self.qf is not None:                           # what the core sees: the virtual FR3 pose of the latent
                    fu_ = self._fk_intent(qt); ff = self.fk.forward(self.qf)
                    mf_ = np.degrees(np.minimum(self.qf[0].cpu().numpy() - self.lim_f[:, 0].cpu().numpy(),
                                                self.lim_f[:, 1].cpu().numpy() - self.qf[0].cpu().numpy()))
                    lat = (f"{float((ff[0, :3] - fu_[0, :3]).norm()) * 1000:.1f} mm, rot6d "
                           f"{float((ff[0, 3:9] - fu_[0, 3:9]).norm()):.3f}, FR3 margin min {mf_.min():.0f} deg (j{int(mf_.argmin()) + 1})")
                print(f"      [arm] latent FR3 pose vs this arm's TCP: {lat}")
                print(f"      [arm] step {self.k_dbg:4d} | IK residual {res_p:6.1f} mm, rot6d {res_r:.3f} | "
                      f"joint margin to limit (deg) {np.round(marg, 0).astype(int).tolist()} | IK beyond limit: "
                      f"{over or '-'} | branch lock cut: {'YES' if cut else 'no'} (start from {'decoder' if getattr(self, 'dec_start', False) else 'IK search'}"
                      f"{', IK from ' + self.dec_src if self.dec is not None else ''}) | intent z {float(pos_t[0, 2]):.2f} m, "
                      f"{self._off_down(rot_t):.0f} deg off straight-down | tilt "
                      f"{getattr(self, 'tilt', 0.0):+.0f} deg, landing comp {self.last_comp:.1f} mm | IK step "
                      f"{np.degrees(np.abs(qi - q)).max():.1f} deg", flush=True)
        jd = float(np.degrees(torch.atan2(torch.sin(q_tgt - qt), torch.cos(q_tgt - qt)).abs().max().item()))
        self.max_jump = max(getattr(self, "max_jump", 0.0), jd)    # posture continuity metric (all control layers)
        return q_tgt

    # ------------------------------------------------------------------ start pose
    def start(self, cube_np, sample_random_init, home_q, frac, tries):
        """FR3 start pose (same sampler as the FR3 run) -> new-arm pose with the same TCP, elbow above the
        shoulder-wrist line, arm links > 5 cm above the table. None if there is none (counted as a failure)."""
        m, d, dev = self.m, self.d, self.dev
        if self.o_adr_f is not None:
            mujoco.mj_resetData(self.mf, self.dfr)
            self.dfr.qpos[self.o_adr_f:self.o_adr_f + 3] = cube_np
            mujoco.mj_forward(self.mf, self.dfr)
        q0f = torch.tensor(np.asarray(sample_random_init(self.mf, self.dfr, home_q, self.fj, frac, tries), np.float32)
                           [None], device=dev)
        f0 = self.fk.forward(q0f)
        best = None
        qsave = d.qpos.copy()
        if self.dec is not None and self.dec_kind != "posture":
            # Stage 2b: the arm's own decoder chooses the start posture too, so the posture the control layer starts
            # in (and the branch it then keeps) is the decoder's -- otherwise the branch lock can freeze the arm
            with torch.no_grad():
                cnd = torch.zeros(1, 2, dtype=f0.dtype, device=f0.device) if self.dec_cond else None   # start: not holding
                qd, td = self.dec(f0[:, :3], f0[:, 3:9], cnd)
            tdeg = float(np.degrees(td[0].item()))
            tgt = self._tilted(f0[:, 3:9], tdeg) if abs(tdeg) > 0.5 else f0[:, 3:9]
            qu = self._ik(qd, f0[:, :3], tgt, iters=60)
            qu = torch.atan2(torch.sin(qu), torch.cos(qu))
            inside = not ((qu < self.lim_t[:, 0]) | (qu > self.lim_t[:, 1])).any()
            if inside and (self.enc_u.forward(qu)[0, :3] - f0[0, :3]).norm().item() < 0.003:
                d.qpos[self.qadr] = qu[0].cpu().numpy(); mujoco.mj_kinematics(m, d)
                if min(d.xpos[i][2] for i in self.arm_links) > 0.05:
                    best = (qu[0].cpu().numpy(), 0.0)
            self.dec_start = best is not None
        for s_ in range(0 if best is not None else 24):
            qs = self.seed0 + (0 if s_ == 0 else 0.5 * torch.randn_like(self.seed0))
            qu = self._ik(qs, f0[:, :3], f0[:, 3:9], iters=60)
            qu = torch.atan2(torch.sin(qu), torch.cos(qu))
            if self.a.ik_limits == "on" and ((qu < self.lim_t[:, 0]) | (qu > self.lim_t[:, 1])).any():
                continue                                       # start pose beyond the joint limits
            if (self.enc_u.forward(qu)[0, :3] - f0[0, :3]).norm().item() < 0.003:
                d.qpos[self.qadr] = qu[0].cpu().numpy(); mujoco.mj_kinematics(m, d)
                up = d.xpos[self.b_el][2] - 0.5 * (d.xpos[self.b_sh][2] + d.xpos[self.b_wr][2])
                clear = min(d.xpos[i][2] for i in self.arm_links)
                if up > 0.02 and clear > 0.05 and (best is None or up > best[1]):
                    best = (qu[0].cpu().numpy(), up)
        if best is None and getattr(self.a, "start_relax", False):
            why = {"limits": 0, "pos": 0, "elbow_down": 0, "low_link": 0}; pe_min = 1e9; up_max = -1e9
            for s_ in range(48):                                # position exact, orientation as close as possible
                qs = self.seed0 + (0 if s_ == 0 else (0.5 if s_ < 24 else 1.5) * torch.randn_like(self.seed0))
                qu = self.tcp_ik(self.enc_u, qs, f0[:, :3], f0[:, 3:9], iters=150, w_rot=0.03)
                qu = torch.atan2(torch.sin(qu), torch.cos(qu))
                if self.a.ik_limits == "on" and ((qu < self.lim_t[:, 0]) | (qu > self.lim_t[:, 1])).any():
                    why["limits"] += 1; continue
                fu = self.enc_u.forward(qu)
                pe = (fu[0, :3] - f0[0, :3]).norm().item(); pe_min = min(pe_min, pe)
                if pe >= 0.003:
                    why["pos"] += 1
                else:
                    d.qpos[self.qadr] = qu[0].cpu().numpy(); mujoco.mj_kinematics(m, d)
                    up = d.xpos[self.b_el][2] - 0.5 * (d.xpos[self.b_sh][2] + d.xpos[self.b_wr][2])
                    clear = min(d.xpos[i][2] for i in self.arm_links)
                    rot = (fu[0, 3:9] - f0[0, 3:9]).norm().item()
                    up_max = max(up_max, up)
                    if up <= self.a.start_relax_up: why["elbow_down"] += 1
                    elif clear <= 0.05: why["low_link"] += 1
                    elif best is None or rot < best[2]:
                        best = (qu[0].cpu().numpy(), up, rot)
            if best is None:
                print(f"      [start] relaxed search failed: start TCP {np.round(f0[0, :3].cpu().numpy(), 3)}, "
                      f"rejected {why}, closest position {pe_min * 1000:.1f} mm, highest elbow {up_max * 1000:.0f} mm", flush=True)
            else:
                print(f"      [start] relaxed: FR3 start position reached, orientation off by ~{np.degrees(best[2] / 1.414):.0f} deg, elbow {best[1] * 1000:.0f} mm",
                      flush=True)
        d.qpos[:] = qsave
        if best is None:
            return None
        self.branch = [torch.sign(torch.tensor(best[0][j])).to(dev) for j in self.branch_j]
        self.qf = None
        self.n_flip = 0
        self.tilt = 0.0
        self.tilt_used = 0.0
        self.grasp_tilt = None
        self.comp_vec = np.zeros(3)
        self.dec_hold = False
        self.max_jump = 0.0
        self.n_fallback = 0
        return best[0]