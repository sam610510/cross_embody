"""
The TEACHER of a new arm's decoder: for an intent (TCP position + orientation in the FR3 convention) find joint
angles of THIS arm that realise it within its own limits. Written once, arm-agnostic: everything comes from the
arm's FK encoder (robots.yaml / MJCF) and the scene (table height, the two cameras).

Variables per intent: joint angles q and a tilt t of the gripper about its finger axis (same two cube faces).
Cost (all terms geometric, no physics):
  position     |p(q) - p*|^2 / (1 mm)^2                         must be met
  orientation  |r6(q) - r6*(t)|^2 / 0.02^2                       the intent turned by t about the finger axis
  tilt         w_tilt (t / 10 deg)^2                             as upright as possible
  table        w_table relu(clear - (z_point - r_link - z_table))^2 / (1 cm)^2   arm points above the table
  cameras      w_cam   relu(r_link + 2 cm - dist(point, camera->target line))^2 / (1 cm)^2   do not hide the target
  joint limits projected 2 deg inside the real limits (continuous joints are free); soft barrier within 6 deg;
               a solution counts only if every limited joint is >= 3 deg from its limit
Arm points (camera term: only those > cam_near = 20 cm from the target; the hand must be near it) = 6 points on shoulder->elbow, elbow->wrist and wrist->(70 % of the way to the TCP) -- the fingers
themselves must reach the table and are not checked.
Start: the arm's home pose (robots.yaml ik_seed) with the base joint turned towards the target.
Solved by Gauss-Newton IK (tcp_ik) at t = 0 for the start, then Adam on (q, t); several seeds in a fixed
preference order (ik_seed first) -> the first seed that meets position + the penalties is taken, so neighbouring
intents get solutions on the same branch (smooth labels for the student).
"""
import math

import numpy as np
import torch


def rot_axis_angle(ax, t):
    """batched Rodrigues: ax (B,3) unit, t (B,) rad -> (B,3,3)"""
    B = ax.shape[0]
    K = torch.zeros(B, 3, 3, dtype=ax.dtype, device=ax.device)
    K[:, 0, 1], K[:, 0, 2] = -ax[:, 2], ax[:, 1]
    K[:, 1, 0], K[:, 1, 2] = ax[:, 2], -ax[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -ax[:, 1], ax[:, 0]
    s, c = torch.sin(t)[:, None, None], torch.cos(t)[:, None, None]
    return torch.eye(3, dtype=ax.dtype, device=ax.device)[None] + s * K + (1 - c) * (K @ K)


class ArmTeacher:
    def __init__(self, enc, lim, wrap, C, r6_cols, cams, ik_fn=None, ik_seed=None, table_z=0.0,
                 tilt_max_deg=30.0, w_tilt=1.0, w_table=1.0, w_cam=1.0, r_link=0.06, clear=0.02, cam_near=0.20,
                 hard_margin_deg=2.0, soft_margin_deg=6.0, ok_margin_deg=3.0, w_lim=1.0, device="cpu"):
        self.enc, self.dev = enc, device
        self.dof = lim.shape[0]
        lt = np.asarray(lim, np.float64).copy()
        wr = np.asarray(wrap, bool)
        self.lim_lo = torch.tensor(lt[:, 0], dtype=torch.float32, device=device)     # the real limits
        self.lim_hi = torch.tensor(lt[:, 1], dtype=torch.float32, device=device)
        self.limited = torch.tensor(~wr, device=device)
        lt[~wr, 0] += math.radians(hard_margin_deg); lt[~wr, 1] -= math.radians(hard_margin_deg)
        lt[wr] = [-1e6, 1e6]
        self.lo = torch.tensor(lt[:, 0], dtype=torch.float32, device=device)       # projection bounds (with margin)
        self.hi = torch.tensor(lt[:, 1], dtype=torch.float32, device=device)
        self.soft_m, self.ok_m, self.w_lim = math.radians(soft_margin_deg), math.radians(ok_margin_deg), w_lim
        self.C = torch.tensor(np.asarray(C), dtype=torch.float32, device=device)
        self.r6_cols = bool(r6_cols)
        self.cams = torch.tensor(np.asarray(cams), dtype=torch.float32, device=device)       # (ncam, 3)
        self.ik_fn = ik_fn
        s0 = np.asarray(ik_seed if ik_seed is not None else np.clip(np.asarray(lim).mean(1), -np.pi, np.pi), np.float32)
        self.seed0 = torch.tensor(s0, device=device)
        self.table_z, self.tmax = table_z, math.radians(tilt_max_deg)
        self.w_tilt, self.w_table, self.w_cam = w_tilt, w_table, w_cam
        self.r_link, self.clear = r_link, clear
        self.cam_near = cam_near

    def seed_for(self, p_t):
        """the home pose (ik_seed) with the base joint turned towards each target: the TCP azimuth of the home pose
        is measured once by FK, joint 1 is rotated by the azimuth difference (joint 1 = vertical base axis)"""
        with torch.no_grad():
            if not hasattr(self, "_az0"):
                f0 = self.enc.forward(self.seed0[None])[0, :3]
                self._az0 = torch.atan2(f0[1], f0[0])
            d = torch.atan2(p_t[:, 1], p_t[:, 0]) - self._az0
            q = self.seed0[None].repeat(p_t.shape[0], 1)
            q[:, 0] = q[:, 0] + torch.atan2(torch.sin(d), torch.cos(d))
            return torch.max(torch.min(q, self.hi), self.lo)

    # -------------------------------------------------------------- rotations in the encoder's r6 convention
    def R_from_r6(self, r6):
        if self.r6_cols:
            a, b = r6[:, 0:3], r6[:, 3:6]
        else:
            a, b = r6[:, 0::2], r6[:, 1::2]
        a = a / a.norm(dim=1, keepdim=True)
        b = b - a * (a * b).sum(1, keepdim=True); b = b / b.norm(dim=1, keepdim=True)
        return torch.stack([a, b, torch.cross(a, b, dim=1)], 2)

    def r6_from_R(self, R):
        return torch.cat([R[:, :, 0], R[:, :, 1]], 1) if self.r6_cols else R[:, :, :2].reshape(-1, 6)

    def finger_axis(self, R_int):
        """finger axis in the world for intent rotations R_int (B,3,3): R_phys = R_enc C^T, column y"""
        return (R_int @ self.C.T)[:, :, 1]

    def tilted(self, r6, t):
        R = self.R_from_r6(r6)
        return self.r6_from_R(rot_axis_angle(self.finger_axis(R), t) @ R)

    def intent_down(self, yaw):
        """intent orientation 'gripper straight down, finger axis at yaw' (B,) rad -> r6 (B,6)"""
        z = torch.tensor([0.0, 0.0, -1.0], device=self.dev).expand(len(yaw), 3)
        y = torch.stack([-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)], 1)
        Rp = torch.stack([torch.cross(y, z, dim=1), y, z], 2)
        return self.r6_from_R(Rp @ self.C)

    def landing_offset(self, r6, d, half=0.025):
        """(B,3) horizontal offset of where a cube held in the gripper lands when released while tilted by d (B,) rad
        about the finger axis RELATIVE to how it was grasped (it was grasped lying flat): it lands on its lowest bottom
        edge and falls flat about it. Same geometry as NewArm._landing_offset."""
        R = self.R_from_r6(r6)
        Rp = R @ self.C.T                                         # gripper frame = the cube's face frame (upright)
        Rr = rot_axis_angle(self.finger_axis(R), d)
        corners = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                v = Rp[:, :, 0] * (sx * half) + Rp[:, :, 1] * (sy * half)
                v = v + torch.tensor([0.0, 0.0, -half], device=r6.device)
                corners.append((Rr @ v[..., None])[..., 0])
        Cn = torch.stack(corners, 1)                               # (B,4,3)
        idx = Cn[..., 2].argsort(1)[:, :2]                         # the two lowest corners = the edge it lands on
        e = torch.gather(Cn, 1, idx[..., None].expand(-1, -1, 3)).mean(1)
        e = torch.cat([e[:, :2], torch.zeros_like(e[:, :1])], 1)
        n = e.norm(dim=1, keepdim=True)
        off = e - half * e / n.clamp_min(1e-9)
        return torch.where(n > 1e-6, off, torch.zeros_like(off))

    # -------------------------------------------------------------- penalties
    def lim_margin(self, q):
        """(B,) smallest distance [rad] of a limited joint to its limit, and the soft barrier penalty"""
        d = torch.minimum(q - self.lim_lo, self.lim_hi - q)
        d = torch.where(self.limited[None], d, torch.full_like(d, 10.0))
        pen = (torch.relu(self.soft_m - d) ** 2).sum(1) / math.radians(1.0) ** 2
        return d.amin(1), pen

    def arm_points(self, q):
        pos, _ = self.enc._key_frames(q)
        S, E, W = pos["shoulder"], pos["elbow"], pos["wrist"]
        T = pos["ee"] if "ee" in pos else self.enc.forward(q)[:, :3]
        segs = [(S, E, 1.0), (E, W, 1.0), (W, T, 0.7)]
        u = torch.linspace(0, 1, 6, device=q.device)
        return torch.cat([A[:, None] + (f * u)[None, :, None] * (B_ - A)[:, None] for A, B_, f in segs], 1)  # (B,P,3)

    def penalties(self, q, target):
        P = self.arm_points(q)
        table = torch.relu(self.clear - (P[..., 2] - self.r_link - self.table_z))                  # (B,P)
        cam = []
        for c in self.cams:                                      # distance of each point to the camera->target line
            d = target - c                                       # (B,3)
            L = d.norm(dim=1, keepdim=True).clamp_min(1e-6); u = d / L
            v = P - c                                            # (B,P,3)
            s = (v * u[:, None]).sum(-1).clamp(min=0.0)
            s = torch.minimum(s, L - 0.03)                       # up to 3 cm before the target
            dist = (v - s[..., None] * u[:, None]).norm(dim=-1)
            far = ((P - target[:, None]).norm(dim=-1) > self.cam_near).float()   # the hand itself is near the target
            cam.append(torch.relu(self.r_link + 0.02 - dist) * far)
        cam = torch.stack(cam, 0).amax(0)
        return (table ** 2).sum(1) / 0.01 ** 2, (cam ** 2).sum(1) / 0.01 ** 2, table.amax(1), cam.amax(1)

    # -------------------------------------------------------------- solve
    def solve(self, p_t, r6_t, iters=200, n_seeds=6, lr=0.02, gen=None, hold=None, g=None, q_ref=None,
              w_cont=1.0, cont_deg=15.0):
        """p_t (B,3), r6_t (B,6) intents -> q (B,dof), tilt (B,) rad, info dict.
        hold (B,) 0/1 and g (B,) rad: the cube is in the hand, grasped (lying flat) with tilt g. Then p_t is where the
        CUBE must land: the TCP target is p_t - landing_offset(t - g), and the preferred tilt is g (cube flat again).
        q_ref (B,dof): the arm's CURRENT joints. Then the teacher answers "which posture should the arm take from here":
        q_ref is the first seed and a continuity cost w_cont * sum(dq / cont_deg)^2 keeps the solution near it, so the
        arm only changes posture (branch, elbow) when its preferences (limits, table, cameras, tilt) require it."""
        B = p_t.shape[0]
        hold = torch.zeros(B, device=self.dev) if hold is None else hold.float()
        g = torch.zeros(B, device=self.dev) if g is None else g * hold
        tcp_target = lambda t: p_t - hold[:, None] * self.landing_offset(r6_t, t - g)
        rng = gen or torch.Generator(device="cpu").manual_seed(0)
        s0 = self.seed_for(p_t)                                  # home pose facing the target
        if q_ref is None:
            seeds = [s0]
            for k in range(n_seeds - 1):
                seeds.append(s0 + 0.6 * torch.randn(B, self.dof, generator=rng).to(self.dev))
        else:                                                    # from the current joints first, then the home pose
            seeds = [q_ref, s0]
            for k in range(max(0, n_seeds - 2)):
                seeds.append(q_ref + 0.4 * torch.randn(B, self.dof, generator=rng).to(self.dev))
        wrapd = lambda d: torch.atan2(torch.sin(d), torch.cos(d))
        cont = (lambda q: w_cont * (wrapd(q - q_ref) / math.radians(cont_deg)).pow(2).sum(1)) if q_ref is not None \
            else (lambda q: torch.zeros(B, device=self.dev))
        best_q = torch.zeros(B, self.dof, device=self.dev); best_t = torch.zeros(B, device=self.dev)
        done = torch.zeros(B, dtype=torch.bool, device=self.dev)
        best_cost = torch.full((B,), float("inf"), device=self.dev)
        info = {}
        for k, q0 in enumerate(seeds):                          # fixed preference order
            q0 = torch.max(torch.min(q0, self.hi), self.lo)
            if self.ik_fn is not None:
                with torch.no_grad():
                    for _ in range(30):
                        q0 = torch.max(torch.min(self.ik_fn(self.enc, q0, p_t, r6_t, 1), self.hi), self.lo)
            q = q0.clone().requires_grad_(True)
            t = g.clone().requires_grad_(True)                    # start at the preferred tilt (0, or the grasp tilt)
            for phase in (0, 1):                                 # 0: upright (t = 0); 1: tilt allowed if still needed
                if phase == 1:
                    with torch.no_grad():
                        f = self.enc.forward(q)
                        _, _, tab, cam = self.penalties(q, p_t)
                        need = (((f[:, :3] - tcp_target(t)).norm(dim=1) > 0.002)
                                | ((f[:, 3:9] - self.tilted(r6_t, t)).norm(dim=1) > 0.03)
                                | (tab > 0.005) | (cam > 0.005) | (self.lim_margin(q)[0] < self.ok_m)).float()
                    if need.sum() == 0:
                        break
                opt = torch.optim.Adam([q, t] if phase else [q], lr=lr)
                for _ in range(iters):
                    f = self.enc.forward(q)
                    tgt = self.tilted(r6_t, t)
                    lp = ((f[:, :3] - tcp_target(t)) ** 2).sum(1) / 0.001 ** 2
                    lr6 = ((f[:, 3:9] - tgt) ** 2).sum(1) / 0.02 ** 2
                    lt = self.w_tilt * ((t - g) / math.radians(10)) ** 2
                    ptab, pcam, _, _ = self.penalties(q, p_t)
                    _, plim = self.lim_margin(q)
                    w = need if phase else torch.ones(B, device=self.dev)     # phase 1 moves only what still needs it
                    loss = (w * (lp + lr6 + lt + self.w_table * ptab + self.w_cam * pcam + self.w_lim * plim
                                 + cont(q))).sum()
                    opt.zero_grad(); loss.backward(); opt.step()
                    with torch.no_grad():
                        q.data = torch.max(torch.min(q.data, self.hi), self.lo)
                        t.data = t.data.clamp(-self.tmax, self.tmax)
            with torch.no_grad():
                f = self.enc.forward(q)
                ep = (f[:, :3] - tcp_target(t)).norm(dim=1) * 1000
                er = (f[:, 3:9] - self.tilted(r6_t, t)).norm(dim=1)
                _, _, tab, cam = self.penalties(q, p_t)
                lm, _ = self.lim_margin(q)
                cost = ep + 100 * er + 1000 * (tab + cam) + 100 * torch.relu(self.ok_m - lm) + cont(q)
                good = (ep < 2.0) & (er < 0.03) & (tab < 0.005) & (cam < 0.005) & (lm >= self.ok_m)
                take = (~done) & (good | (cost < best_cost))
                best_q[take], best_t[take], best_cost[take] = q.detach()[take], t.detach()[take], cost[take]
                done = done | good
        with torch.no_grad():
            f = self.enc.forward(best_q)
            _, _, tab, cam = self.penalties(best_q, p_t)
            info = dict(pos_mm=(f[:, :3] - tcp_target(best_t)).norm(dim=1) * 1000,
                        comp_mm=(hold[:, None] * self.landing_offset(r6_t, best_t - g)).norm(dim=1) * 1000, rot=(f[:, 3:9] - self.tilted(r6_t, best_t)).norm(dim=1),
                        table=tab, cam=cam, lim_deg=torch.rad2deg(self.lim_margin(best_q)[0]), ok=done,
                        jump_deg=(torch.rad2deg(wrapd(best_q - q_ref).abs().amax(1)) if q_ref is not None
                                  else torch.zeros(B, device=self.dev)))
        return best_q, best_t, info


class ArmDecoder(torch.nn.Module):
    """the STUDENT: intent (TCP position + r6, FR3 convention) -> this arm's joint angles + gripper tilt.
    Limited joints come out inside their limits (sigmoid); continuous joints unbounded; tilt via tanh."""
    def __init__(self, dof, lo, hi, wrap, tilt_max_deg, hidden=512, depth=4, n_cond=0):
        super().__init__()
        self.dof, self.n_cond = dof, n_cond
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.float32))
        self.register_buffer("wrap", torch.as_tensor(wrap, dtype=torch.bool))
        self.tmax = math.radians(tilt_max_deg)
        layers, d = [], 9 + n_cond
        for _ in range(depth):
            layers += [torch.nn.Linear(d, hidden), torch.nn.GELU()]; d = hidden
        layers += [torch.nn.Linear(d, dof + 1)]
        self.net = torch.nn.Sequential(*layers)

    def forward(self, p, r6, cond=None):
        x = [p, r6] + ([cond] if self.n_cond else [])
        o = self.net(torch.cat(x, 1))
        lim = self.lo + (self.hi - self.lo) * torch.sigmoid(o[:, :self.dof])
        q = torch.where(self.wrap[None], o[:, :self.dof], lim)
        return q, self.tmax * torch.tanh(o[:, self.dof])


class ArmPostureDecoder(torch.nn.Module):
    """the posture STUDENT (Stage 2b v3): (intent, holding + grasp tilt, CURRENT joints) -> this arm's next posture
    + gripper tilt. The arm's own decoder alone decides how the intent is realised: which posture / branch, how
    much tilt, the landing compensation while holding -- the decision core only gives the TCP intent.
    Output = current joints + a learned change (last layer zero-initialised: starts as "stay"), so postures are
    continuous unless the teacher showed that a reconfiguration is needed. Current joints enter as sin / cos."""
    def __init__(self, dof, lo, hi, wrap, tilt_max_deg, hidden=512, depth=4, n_cond=2):
        super().__init__()
        self.dof, self.n_cond = dof, n_cond
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.float32))
        self.register_buffer("wrap", torch.as_tensor(wrap, dtype=torch.bool))
        self.tmax = math.radians(tilt_max_deg)
        layers, d = [], 9 + n_cond + 2 * dof
        for _ in range(depth):
            layers += [torch.nn.Linear(d, hidden), torch.nn.GELU()]; d = hidden
        last = torch.nn.Linear(d, dof + 1)
        torch.nn.init.zeros_(last.weight); torch.nn.init.zeros_(last.bias)
        self.net = torch.nn.Sequential(*layers, last)

    def forward(self, p, r6, cond, q_ref):
        o = self.net(torch.cat([p, r6, cond, torch.sin(q_ref), torch.cos(q_ref)], 1))
        return q_ref + o[:, :self.dof], self.tmax * torch.tanh(o[:, self.dof])

    def clamp(self, q):
        """inside the joint limits (continuous joints wrapped)"""
        qc = torch.max(torch.min(q, self.hi), self.lo)
        return torch.where(self.wrap[None], torch.atan2(torch.sin(q), torch.cos(q)), qc)