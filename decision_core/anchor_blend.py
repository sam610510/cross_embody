"""Final approach with the ANCHOR head (vision_core.DecisionCoreVision(anchor=True)).

Far from the target the arm follows the residual TCP chunk. Near it, the TCP POSITION target is taken from the
anchor head instead: an ABSOLUTE target re-computed every step from the observed object, so the last centimetres
do not depend on a chain of small residual steps. Blended between r_out (residual only) and r_in (anchor only).

OBJECT-SET core (objs=[...], the default for new checkpoints) -- no task rule:
    j      = argmax of the selection logits at chunk step k       (which object the gripper is working on; or none)
    target = obs[j] + REL_M * offset[k, j]
    alpha  from the xy distance TCP - obs[j];  0 if j = none, p(j) < anc_pmin or obs[j] unknown
    The same code serves pick-and-place (cube -> tape), the drawer (handle -> none while pulling -> cube -> tape)
    and any later task: only the object list changes.
ORIGINAL core (old checkpoints, 6 outputs): open gripper -> cube + offset, closed -> tape + offset (task rule).

The orientation always comes from the residual output (or, with --lock_rot on, the orientation at the moment the
gripper closed, while it stays closed).

    blend = AnchorBlend(core, args)
    anc = core.last_anc[0]                  # right after a core forward pass
    pos = blend(pos_res, anc, tcp_now, cube_obs, tape_obs, closed)             # objects cube / tape
    pos = blend(pos_res, anc, tcp_now, None, None, closed, obs={"handle": h, "cube": c, "tape": t})   # any set
"""
import argparse

import numpy as np
import torch

from decision_core.vision_core import REL_M


def add_args(ap: argparse.ArgumentParser):
    ap.add_argument("--anchor_mode", choices=["auto", "off"], default="auto",
                    help="auto: use the anchor head for the final approach if the checkpoint has one")
    ap.add_argument("--anc_k", type=int, default=3, help="chunk step of the anchored target (0 = next step)")
    ap.add_argument("--anc_r_in", type=float, default=0.03, help="anchor only within this xy distance [m]")
    ap.add_argument("--anc_r_out", type=float, default=0.06, help="residual only beyond this xy distance [m]")
    ap.add_argument("--anc_dist", choices=["xy", "3d"], default="xy",
                    help="object-set core: distance TCP - selected object for the blend. xy (pick-and-place: the gripper "
                         "comes down from above) or 3d (objects approached from the side, e.g. a drawer handle: a TCP "
                         "far ABOVE the object must not count as near)")
    ap.add_argument("--anc_pmin", type=float, default=0.5,
                    help="object-set core: use the anchor only if the selected object has at least this probability")
    ap.add_argument("--lock_rot", choices=["on", "off"], default="off",
                    help="with the anchor head: while the gripper is closed, keep the TCP orientation it had when it "
                         "closed (as the experts do while carrying) instead of the residual's drifting orientation")
    ap.add_argument("--anc_vmax", type=float, default=0.0,
                    help="while the anchor is active (alpha > 0): the TCP target may be at most anc_vmax / anc_hz "
                         "from the current TCP [m/s]. The anchor target is ABSOLUTE (where the expert would be k steps "
                         "ahead), so from an off-distribution state (e.g. carried too high) it can jump several cm and "
                         "the arm then runs there at full joint speed and overshoots. 0 = off")
    ap.add_argument("--anc_hz", type=float, default=30.0, help="control rate for --anc_vmax [Hz]")


class AnchorBlend:
    def __init__(self, core, args):
        self.on = bool(getattr(core, "anchor", False)) and args.anchor_mode != "off"
        self.core = core
        self.objs = list(getattr(core, "objs", None) or [])        # [] = original cube / tape core
        self.k = int(args.anc_k)
        self.r_in, self.r_out = float(args.anc_r_in), float(args.anc_r_out)
        self.pmin = float(getattr(args, "anc_pmin", 0.5))
        self.nd = 3 if getattr(args, "anc_dist", "xy") == "3d" else 2
        self.last_alpha = 0.0
        self.last_sel = None                                        # object-set core: selected object (or None)
        self.lock = args.lock_rot == "on" and self.on
        self.r6_lock = None
        self.step_max = float(getattr(args, "anc_vmax", 0.0)) / float(getattr(args, "anc_hz", 30.0))
        self.n_clamp = 0

    def rot(self, r6_res, r6_now, closed):
        """orientation target (rot6d, same convention as fk): residual while open; while closed the orientation
        at the moment of closing (the cube turns with the wrist, so a drifting wrist = a drifting cube yaw)"""
        if not self.lock:
            return r6_res
        if not closed:
            self.r6_lock = None
            return r6_res
        if self.r6_lock is None:
            self.r6_lock = r6_now.detach().clone()
        return self.r6_lock

    def _target_objs(self, anc, tcp_now, obs):
        """object set: (alpha distance, absolute anchored target) or None"""
        off, logit = self.core.split_anc(anc)                       # (K, N, 3), (K, N+1)
        k = min(self.k, off.shape[0] - 1)
        p = torch.softmax(logit[k].float(), -1)
        j = int(p.argmax())
        self.last_sel = self.objs[j] if j < len(self.objs) else None
        if j >= len(self.objs) or float(p[j]) < self.pmin:
            return None
        o = obs.get(self.objs[j])
        if o is None:
            return None
        d = float(np.linalg.norm(np.asarray(tcp_now)[:self.nd] - np.asarray(o)[:self.nd]))
        return d, torch.as_tensor(np.asarray(o, np.float32), device=anc.device) + off[k, j] * REL_M

    def __call__(self, pos_res, anc, tcp_now, cube_obs, tape_obs, closed, obs=None):
        """pos_res (3,) torch residual TCP target, anc (K, n_out) torch, tcp_now / cube_obs / tape_obs (3,) numpy;
        obs: {object name: observed position (3,) or None} (object-set core; default {cube, tape})"""
        self.last_alpha = 0.0
        if not self.on or anc is None:
            return pos_res
        if self.objs:
            obs = obs if obs is not None else {"cube": cube_obs, "tape": tape_obs}
            r = self._target_objs(anc, tcp_now, obs)
            if r is None:
                return pos_res
            d, p_anc = r
            p_anc = p_anc.to(pos_res.dtype)
        else:
            if cube_obs is None or tape_obs is None:
                return pos_res
            k = min(self.k, anc.shape[0] - 1)
            if closed:
                d = float(np.linalg.norm(np.asarray(cube_obs)[:2] - np.asarray(tape_obs)[:2]))
                p_anc = torch.as_tensor(tape_obs, dtype=pos_res.dtype, device=pos_res.device) + anc[k, 3:] * REL_M
            else:
                d = float(np.linalg.norm(np.asarray(tcp_now)[:2] - np.asarray(cube_obs)[:2]))
                p_anc = torch.as_tensor(cube_obs, dtype=pos_res.dtype, device=pos_res.device) + anc[k, :3] * REL_M
        a = float(np.clip((self.r_out - d) / max(1e-6, self.r_out - self.r_in), 0.0, 1.0))
        self.last_alpha = a
        p = (1 - a) * pos_res + a * p_anc
        if self.step_max > 0 and a > 0:                  # no jumps towards an absolute anchor target
            tcp = torch.as_tensor(tcp_now, dtype=p.dtype, device=p.device)
            dv = p - tcp
            n = float(dv.norm())
            if n > self.step_max:
                p = tcp + dv * (self.step_max / n)
                self.n_clamp += 1
        return p