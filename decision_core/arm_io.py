"""
Robot I/O of the control layer in SIMULATION: one interface for the FR3 and for every arm of configs/robots.yaml,
in a MuJoCo scene (FR3: build_scene.py; other arms: build_scene_arm.py, NEW_ARM=<entry>).

Everything the decision core and the generic control layer need from an arm goes through this class:
  q() / qt()           measured joints (numpy / torch (1, dof))
  feat(qt)             FK-encoder features of this arm (1, F): [p_ee, rot6d, v_SE, v_SW, ...] in the FR3 convention
                       (ee_rotation of robots.yaml) -- the core reads [:9], the generic layer the key frames
  finger()             Franka-equivalent finger value (half the gap, 0..0.04 m) -- what the core was trained on
  set_grip(closed)     gripper command
  step(q_cmd)          one control period of this arm's own servo (joint_tracker.JointTracker, own dynamics)
  tcp()                TCP position / rotation (physics)
  lim, wrap, vstep     joint limits, continuous joints, velocity limit per control step
  robot_b, grip_b      body sets (contacts: the gripper may touch the handle)
On the real robot the same methods are backed by the robot driver (q, gripper, servoJ / impedance) -- the control
layer above does not change.
"""
import os
import re

import mujoco
import numpy as np
import torch

R = os.path.expanduser("~/cross_embody")
PREFIX, MOUNT, TCP_SITE = "arm_", "arm_mount", "arm_tcp_site"          # as build_scene_arm.py
ALIASES = {"ur5e": "ur5e_menagerie", "kuka": "kuka_iiwa14"}
FR3_VSTEP = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])       # rad/s (eval_drawer.py VSTEP * 30)


def robot_entry(name):
    return ALIASES.get(name, name)


def _name(m, t, i):
    return mujoco.mj_id2name(m, t, i) or ""


def subtree(m, root):
    out = {root}
    for b in range(m.nbody):
        p = b
        while p > 0:
            p = m.body_parentid[p]
            if p == root:
                out.add(b); break
    return out


def scene_flags(name):
    """gen_vision_data.Scene flags for the render scenes of this arm"""
    if name == "fr3":
        return []
    import yaml
    cfg = yaml.safe_load(open(os.path.join(R, "configs", "robots.yaml")))[robot_entry(name)]
    gp = (cfg.get("gripper") or {}).get("prefix", "grip_")
    return ["--scene_module", "build_scene_arm", "--robot_root", MOUNT,
            "--arm_joint_regex", rf"{PREFIX}(?!{re.escape(gp)}).*", "--finger_joint_regex", rf"{PREFIX}{re.escape(gp)}.*",
            "--ee_site", TCP_SITE]


class SimArm:
    def __init__(self, m, d, name, dev, control_hz=30, sim_hz=500, kp=900.0, kd=60.0, verbose=True, grip_open="franka"):
        import yaml
        from fk_encoder.fk_encoder import FKEncoder
        from joint_tracker import JointTracker, FR3_TAU, UR5E_TAU
        self.m, self.d, self.dev = m, d, dev
        self.name = robot_entry(name)
        self.hz, self.sub = control_hz, sim_hz // control_hz
        ry = os.path.join(R, "configs", "robots.yaml")
        J = mujoco.mjtObj.mjOBJ_JOINT; B = mujoco.mjtObj.mjOBJ_BODY; A = mujoco.mjtObj.mjOBJ_ACTUATOR
        if self.name == "fr3":
            names = [f"fr3_joint{i}" for i in range(1, 8)]
            arm_j = [mujoco.mj_name2id(m, J, n) for n in names]
            self.arm_acts = [mujoco.mj_name2id(m, A, n) for n in names]
            self.g_act = mujoco.mj_name2id(m, A, "hand_actuator8")
            self.G_OPEN, self.G_CLOSED = 255.0, 0.0
            self.f_adr = m.jnt_qposadr[mujoco.mj_name2id(m, J, "hand_finger_joint1")]
            self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
            root = mujoco.mj_name2id(m, B, "fr3_link0")
            self.robot_b = subtree(m, root)
            self.grip_b = {mujoco.mj_name2id(m, B, n) for n in ("hand_left_finger", "hand_right_finger")}
            tau, vel = FR3_TAU, FR3_VSTEP
            self.enc = FKEncoder("fr3", ry, project_root=R, device=dev)
            lim = np.array([m.jnt_range[j] for j in arm_j]); wrap = np.zeros(7, bool)
            seed = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785])
        else:
            cfg = yaml.safe_load(open(ry))[self.name]
            dof = int(cfg["arm_dof"])
            gcfg = cfg.get("gripper") or {}
            gp = PREFIX + gcfg.get("prefix", "grip_")
            sub = subtree(m, mujoco.mj_name2id(m, B, MOUNT))
            arm_j = [j for j in range(m.njnt) if m.jnt_bodyid[j] in sub and not _name(m, J, j).startswith(gp)
                     and int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))][:dof]
            self.arm_acts = [i for i in range(m.nu) if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT)
                             and m.actuator_trnid[i, 0] in arm_j]
            g_acts = [i for i in range(m.nu) if _name(m, A, i).startswith(gp)]
            if not g_acts:
                raise SystemExit(f"[{self.name}] no gripper actuator with prefix {gp}")
            self.g_act = g_acts[0]
            lo_c, hi_c = m.actuator_ctrlrange[self.g_act]
            self.G_OPEN, self.G_CLOSED = (lo_c, hi_c) if gcfg.get("open_ctrl", "low") == "low" else (hi_c, lo_c)
            fb = gcfg.get("finger_bodies")
            if fb:
                self.pads = [mujoco.mj_name2id(m, B, gp + n) for n in fb]
            else:
                self.pads = [i for i in range(m.nbody) if re.search(r"(left|right)_pad$", _name(m, B, i))
                             and _name(m, B, i).startswith(gp)]
            if len(self.pads) != 2 or min(self.pads) < 0:
                raise SystemExit(f"[{self.name}] two finger bodies needed (robots.yaml gripper.finger_bodies)")
            self.f_adr = None
            self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
            self.robot_b = sub
            self.grip_b = {b for b in sub if _name(m, B, b).startswith(gp) and re.search(r"finger|pad", _name(m, B, b))}
            tau = np.asarray(cfg.get("tau_max", UR5E_TAU), np.float64)
            self.enc = FKEncoder(self.name, ry, project_root=R, device=dev)
            lim, wrap = [], []
            for j in arm_j:                       # the model's own ranges (UR5e: +-2 pi base / wrists, +-pi elbow);
                c = not m.jnt_limited[j]          # only a joint without limits is continuous (angles wrapped)
                lim.append([-np.pi, np.pi] if c else list(m.jnt_range[j])); wrap.append(c)
            lim, wrap = np.array(lim, float), np.array(wrap, bool)
            vel = np.asarray(cfg.get("vel_limits", [np.pi] * dof), np.float64)
            seed = np.asarray(cfg.get("ik_seed", np.clip(lim.mean(1), -np.pi, np.pi)), np.float64)
        self.joint_names = [_name(m, J, j) for j in arm_j]
        self.dof = len(arm_j)
        self.qadr = np.array([m.jnt_qposadr[j] for j in arm_j]); self.vadr = np.array([m.jnt_dofadr[j] for j in arm_j])
        self.lim, self.wrap, self.seed = lim, wrap, seed
        self.vstep = vel / control_hz
        self.trk = JointTracker(m, self.qadr, self.vadr, tau, actuator_ids=self.arm_acts, kp=kp, kd=kd)
        self.grip_open = grip_open
        if self.f_adr is None:
            self._calibrate_gripper()
        if verbose:
            q = self.seed.copy(); dq = d.qpos.copy(); d.qpos[self.qadr] = q; mujoco.mj_kinematics(m, d)
            err = (self.feat(self.qt())[0, :3].cpu().numpy() - d.site_xpos[self.site]) * 1000
            d.qpos[:] = dq; mujoco.mj_kinematics(m, d)
            print(f"[arm] {self.name}: {self.dof} joints {self.joint_names} | gripper "
                  f"{_name(m, A, self.g_act)} open {self.G_OPEN:g} closed {self.G_CLOSED:g} | TCP check (FK encoder - "
                  f"physics) {np.round(err, 2)} mm" + ("  <-- WARNING > 2 mm" if np.linalg.norm(err) > 2 else ""))

    # ------------------------------------------------------------------ state
    def q(self):
        return self.d.qpos[self.qadr].copy()

    def qt(self):
        return torch.tensor(self.d.qpos[self.qadr].astype(np.float32)[None], device=self.dev)

    def set_q(self, q):
        self.d.qpos[self.qadr] = q; self.d.qvel[self.vadr] = 0.0

    def feat(self, qt):
        return self.enc.forward(qt)

    def tcp(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    # ------------------------------------------------------------------ gripper
    def _pad_dist(self):
        return float(np.linalg.norm(self.d.xpos[self.pads[0]] - self.d.xpos[self.pads[1]]))

    def finger(self):
        if self.f_adr is not None:
            return float(self.d.qpos[self.f_adr])
        return float(np.clip((self._pad_dist() - self.d_closed) / 2, 0.0, 0.04))

    def set_grip(self, closed):
        self.d.ctrl[self.g_act] = self.G_CLOSED if closed else self.G_OPEN

    def _calibrate_gripper(self):
        """finger distance closed (nothing in the hand) and open, with the arm held at its seed pose in free space"""
        m, d = self.m, self.d
        save = d.qpos.copy()
        mujoco.mj_resetData(m, d); d.qpos[self.qadr] = self.seed
        oj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")
        if oj >= 0:
            a = m.jnt_qposadr[oj]; d.qpos[a:a + 3] = [2.0, 2.0, 0.025]
        for closed in (True, False):
            self.set_grip(closed); self.trk.hold(d, int(1.0 * self.hz * self.sub))
            if closed:
                self.d_closed = self._pad_dist()
        self.d_open = self._pad_dist()
        msg = ""
        if self.grip_open == "franka" and self.d_open > self.d_closed + 0.08 + 0.002:
            # open only as wide as the Franka hand (finger value 0.04 = 80 mm more than closed): the core was trained
            # with that opening; a wider gripper (2F-140: 135 mm) hits the drawer walls around the cube
            lo_c, hi_c = self.G_CLOSED, self.G_OPEN
            for _ in range(8):                                     # bisection on the command
                mid = 0.5 * (lo_c + hi_c)
                d.ctrl[self.g_act] = mid; self.trk.hold(d, int(0.6 * self.hz * self.sub))
                if self._pad_dist() < self.d_closed + 0.08:
                    lo_c = mid
                else:
                    hi_c = mid
            self.G_OPEN = hi_c
            d.ctrl[self.g_act] = self.G_OPEN; self.trk.hold(d, int(1.0 * self.hz * self.sub))
            msg = (f" -> open command {self.G_OPEN:.1f} (Franka-equivalent opening, "
                   f"{self._pad_dist() * 1000:.1f} mm; --grip_open full = the gripper's own)")
        print(f"[arm] {self.name}: finger distance closed {self.d_closed * 1000:.1f} mm, open {self.d_open * 1000:.1f} mm{msg}")
        mujoco.mj_resetData(m, d); d.qpos[:] = save; mujoco.mj_forward(m, d)

    # ------------------------------------------------------------------ servo
    def step(self, q_cmd):
        self.trk.step(self.d, q_cmd, self.sub)

    def hold(self, steps):
        self.trk.hold(self.d, steps)