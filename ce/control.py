"""
Controller: Plan -> joint command, for any arm. Wraps decision_core.generic_control (one LM solve per step inside the
per-step velocity box) + a command shaper (velocity / acceleration limit).

Scene: the arm's base plane only (z >= 0 in the base frame), i.e. what the robot's mounting tells; no table model,
no task objects. Extra obstacle boxes can be given (e.g. from perception) -- never simulator truth in reported runs.

posture: "none"  TCP only
         "start" posture hint used once, to choose the start branch (6-dof arms cannot change branch continuously)
         "head"  posture hint every step, weight 1 / sigma^2 (sigma from the core)
         "fixed" posture hint every step with a fixed sigma (ablation)
"""
import numpy as np
import torch

from ce.datatypes import Plan
from decision_core.generic_control import BoxScene, GenericControl

PLANE_HALF = 5.0        # half size of the box that stands for the base plane [m] (effectively infinite)
PLANE_THICK = 0.5


def base_plane_scene(device="cpu"):
    """z >= 0 in the base frame as one large box below the base"""
    return BoxScene(c=[[0.0, 0.0, -PLANE_THICK]], R=[np.eye(3)], h=[[PLANE_HALF, PLANE_HALF, PLANE_THICK]],
                    names=["base_plane"], device=device)


class _Shaper:
    """per-joint velocity / acceleration limit + smoothing (same as eval_drawer._Shaper)"""

    def __init__(self, vstep, accel_steps=3, smooth=0.0):
        self.v = np.asarray(vstep, float); self.a, self.s = self.v / max(1, accel_steps), smooth
        self.dq = np.zeros_like(self.v)

    def __call__(self, q, q_goal):
        dq = np.clip(q_goal - q, -self.v, self.v)
        dq = np.clip(dq, self.dq - self.a, self.dq + self.a)
        self.dq = self.s * self.dq + (1 - self.s) * dq if self.s > 0 else dq
        return q + self.dq


class Controller:
    def __init__(self, enc_cpu, lim, wrap, vstep, scene="base_plane", posture="none", sigma_fixed=0.01,
                 vbox=1.0, accel_steps=3, smooth=0.0, **gc_kw):
        """enc_cpu: this arm's FKEncoder (cpu), lim (dof,2), wrap (dof,), vstep (dof,) = velocity limit / control rate"""
        sc = base_plane_scene() if scene == "base_plane" else (scene if isinstance(scene, BoxScene) else BoxScene())
        self.gc = GenericControl(enc_cpu, lim, wrap, sc, **gc_kw)
        self.vstep = np.asarray(vstep, float)
        self.posture, self.sigma_fixed, self.vbox = posture, sigma_fixed, vbox
        self.shaper_args = (accel_steps, smooth)
        self.reset()

    def reset(self):
        self.shaper = _Shaper(self.vstep, *self.shaper_args)
        self.last = {}

    def hint(self, plan: Plan, force=False):
        if plan.kv is None or (self.posture in ("none", "start") and not force):
            return None
        sg = plan.sigma if self.posture != "fixed" else np.full(2, self.sigma_fixed)
        return GenericControl.posture_target(torch.as_tensor(plan.kv), torch.as_tensor(sg))

    def start(self, plan0: Plan, seed_q, n_seeds=24, gen=None):
        """start pose for the first intent; with posture start/head/fixed the hint chooses the branch"""
        post = self.hint(plan0, force=self.posture != "none")
        return self.gc.start(torch.as_tensor(plan0.tcp9[:3]), torch.as_tensor(plan0.tcp9[3:9]), seed_q,
                             posture=post, n_seeds=n_seeds, gen=gen)

    def __call__(self, q, plan: Plan):
        dq_max = torch.tensor(self.vstep * self.vbox, dtype=torch.float32) if self.vbox > 0 else None
        q_goal = self.gc.solve(torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(plan.tcp9[:3]),
                               torch.as_tensor(plan.tcp9[3:9]), self.hint(plan), dq_max=dq_max)
        self.last = dict(self.gc.last)
        return self.shaper(np.asarray(q, float), q_goal.numpy().astype(float))
