"""
GENERIC CONTROL LAYER: one optimization for every arm and every task. Task knowledge stays in the decision core
(TCP intent + posture hint with its uncertainty); the arm knows only its kinematics (robots.yaml / MJCF through its
FK encoder) and the scene geometry (obstacles as oriented boxes).

Per control step, from the current joints q0:
    q* = argmin  E_tcp + E_post + E_col + E_lim + E_cont        (projected Levenberg-Marquardt, finite-difference J)
  E_tcp   |p(q) - p*|^2 / tcp_mm^2 + |r6(q) - r6*|^2 / rot_tol^2                          the intent (dominant)
  E_post  sum_j c_post^2 |u_j(q) - u_j*|^2 / (sigma_j^2 + sigma0^2)                       posture hint
          u_E = direction shoulder->elbow, u_W = direction shoulder->wrist (unit vectors: comparable across arms,
          each arm's key vectors are normalised by its own upper-arm length); u*, sigma from the core's posture head.
          sigma small (the demos constrain the posture, e.g. pulling a handle)  -> follow the FR3 posture
          sigma large (free space)                                              -> the hint is ~ignored
  E_col   sum_k relu(r_link + clear - sd(x_k)) ^2 / col_mm^2      arm points x_k on shoulder->elbow->wrist->(part of
          the way to the TCP), sd = signed distance to the nearest obstacle box. The hand itself is not checked: tasks
          touch things (handle, cube).
  E_lim   sum relu(soft - margin)^2 / (1 deg)^2, plus projection hard_margin inside the limits (continuous joints free)
  E_cont  c_cont^2 |q - q0|^2 / (30 deg)^2                        stay on the current branch unless needed
No term knows the task (no cube, no tilt rule, no landing compensation, no 'holding' flag).

The layer only needs: an FK encoder (fk_encoder.FKEncoder: forward + _key_frames), joint limits, a BoxScene. Where
those come from (MuJoCo model + state in simulation, robot driver + lab scene file on the real arm) is outside.
"""
import math
import time

import numpy as np
import torch


class BoxScene:
    """obstacles = oriented boxes: centres (M,3), rotations (M,3,3) (columns = box axes in the world), half sizes (M,3)"""

    def __init__(self, c=None, R=None, h=None, names=None, device="cpu"):
        self.dev = device
        self.set(c if c is not None else np.zeros((0, 3)), R if R is not None else np.zeros((0, 3, 3)),
                 h if h is not None else np.zeros((0, 3)))
        self.names = names or []

    def set(self, c, R, h):
        self.c = torch.as_tensor(np.asarray(c), dtype=torch.float32, device=self.dev).reshape(-1, 3)
        self.R = torch.as_tensor(np.asarray(R), dtype=torch.float32, device=self.dev).reshape(-1, 3, 3)
        self.h = torch.as_tensor(np.asarray(h), dtype=torch.float32, device=self.dev).reshape(-1, 3)

    def __len__(self):
        return self.c.shape[0]

    def sdf(self, P):
        """P (..., 3) -> signed distance to the nearest box (...), +inf without obstacles"""
        if len(self) == 0:
            return torch.full(P.shape[:-1], float("inf"), device=P.device)
        loc = torch.einsum("...mi,mij->...mj", P[..., None, :] - self.c, self.R)      # (..., M, 3) box frame
        q = loc.abs() - self.h
        out = torch.relu(q).norm(dim=-1)
        ins = torch.clamp(q.amax(-1), max=0.0)
        return (out + ins).amin(-1)

    def sdf_each(self, x):
        """x (3,) -> signed distance to every box (M,)"""
        loc = torch.einsum("mi,mij->mj", x[None] - self.c, self.R)
        q = loc.abs() - self.h
        return torch.relu(q).norm(dim=-1) + torch.clamp(q.amax(-1), max=0.0)

    # ---------------------------------------------------------------- from a MuJoCo model (simulation)
    @staticmethod
    def mujoco_geoms(m, skip_bodies=(), skip_prefixes=()):
        """colliding geoms (boxes exactly, other shapes by their bounding box; planes skipped) that do not belong to
        the skipped bodies (the arm, the manipulated objects)"""
        import mujoco
        out = []
        for g in range(m.ngeom):
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            if not (m.geom_contype[g] | m.geom_conaffinity[g]) or m.geom_bodyid[g] in skip_bodies:
                continue
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if any(nm.startswith(p) for p in skip_prefixes):
                continue
            out.append(g)
        return out

    def update_from_mujoco(self, m, d, geoms):
        """current poses of the obstacle geoms (moving ones, e.g. the drawer, follow the state)"""
        import mujoco
        geoms = np.asarray(geoms, int)
        Rg = d.geom_xmat[geoms].reshape(-1, 3, 3)
        box = m.geom_type[geoms] == int(mujoco.mjtGeom.mjGEOM_BOX)
        aabb = m.geom_aabb[geoms]                                   # (center offset, half sizes) in the geom frame
        c = d.geom_xpos[geoms] + np.where(box[:, None], 0.0, np.einsum("gij,gj->gi", Rg, aabb[:, :3]))
        h = np.where(box[:, None], m.geom_size[geoms], aabb[:, 3:])
        self.set(c, Rg, h)
        self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or str(g) for g in geoms]


class GenericControl:
    def __init__(self, enc, lim, wrap=None, scene=None, *, tcp_mm=1.0, rot_tol=0.02, c_post=0.05, sigma0=0.002,
                 r_link=0.06, clear=0.01, col_mm=2.0, tcp_frac=0.5, soft_deg=6.0, hard_deg=2.0, c_cont=0.3,
                 iters=15, max_step_deg=12.0, rel_tol=1e-3, post_cmp="full", device="cpu"):
        """post_cmp: how the posture hint is compared --
             "full"   u_E, u_W as unit directions (needs the same bend angle: arm-specific)
             "swivel" only the side the elbow points to, i.e. u_E without its component along u_W (the S->W axis);
                      the bend angle and u_W are fixed by the TCP and this arm's link lengths, so only the swivel is
                      comparable across arms
             "project" the key-vector error projected onto THIS arm's self-motion: the key-vector directions the arm
                      can produce while the TCP stays fixed (A = J_k N, N = null space of the TCP Jacobian), in the
                      sigma-whitened metric -- task-priority redundancy resolution (Nakamura 1987, Siciliano &
                      Slotine 1991) with the hint as the secondary task; = swivel for a 7-DOF arm, nothing for a 6-DOF
                      arm (the hint then only ranks the start branches), more directions for more joints"""
        self.enc, self.dev = enc, device
        self.post_cmp = post_cmp
        self.dof = int(enc.arm_dof)
        lim = np.asarray(lim, np.float64).reshape(self.dof, 2)
        self.wrap = torch.as_tensor(np.zeros(self.dof, bool) if wrap is None else np.asarray(wrap, bool), device=device)
        lo = lim[:, 0] + math.radians(hard_deg); hi = lim[:, 1] - math.radians(hard_deg)
        self.lim_lo = torch.tensor(lim[:, 0], dtype=torch.float32, device=device)
        self.lim_hi = torch.tensor(lim[:, 1], dtype=torch.float32, device=device)
        self.lo = torch.where(self.wrap, torch.full_like(self.lim_lo, -1e6), torch.tensor(lo, dtype=torch.float32, device=device))
        self.hi = torch.where(self.wrap, torch.full_like(self.lim_hi, 1e6), torch.tensor(hi, dtype=torch.float32, device=device))
        self.scene = scene if scene is not None else BoxScene(device=device)
        self.tcp_mm, self.rot_tol, self.c_post, self.sigma0 = tcp_mm, rot_tol, c_post, sigma0
        self.r_link, self.clear, self.col_mm, self.tcp_frac = r_link, clear, col_mm, tcp_frac
        # r_link: one radius [m] for every arm point, or one per point (10 values, ce/link_radius.py from the model's
        # collision geometry: S->E 4 points, E->W 3, W->T 3)
        self._r = torch.as_tensor(np.asarray(r_link, np.float32), device=device)
        self.soft = math.radians(soft_deg); self.c_cont = c_cont
        self.iters, self.max_step = iters, math.radians(max_step_deg)
        self.rel_tol = rel_tol                       # stop when an iteration lowers the cost by less than this fraction
        self.last = {}

    def null_projector(self, q, tgt, eps=1e-4, rtol=1e-3):
        """whitened projector onto the key-vector directions this arm can change at q without moving the TCP"""
        eye = torch.eye(self.dof, device=self.dev)
        T, r6, uE, uW, _ = self.kin(torch.cat([q, q + eps * eye], 0))
        f = torch.cat([T, 0.3 * r6], -1); k = torch.cat([uE, uW], -1)
        Jf = ((f[1:] - f[:1]) / eps).T; Jk = ((k[1:] - k[:1]) / eps).T                  # (9, n), (6, n)
        U, S, Vh = torch.linalg.svd(Jf, full_matrices=True)
        rank = int((S > rtol * S.max()).sum())
        N = Vh[rank:].T                                                                  # (n, m)
        if N.shape[1] == 0:
            return None
        A = tgt["w"][0][:, None] * (Jk @ N)                                              # (6, m) whitened
        return A @ torch.linalg.pinv(A, rtol=1e-6)                                       # (6, 6)

    @staticmethod
    def side(uE, uW):
        """unit direction the elbow points to, perpendicular to the shoulder->wrist axis (the swivel)"""
        e = uE - (uE * uW).sum(-1, keepdim=True) * uW
        return e / e.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def set_spheres(self, spheres):
        """collision spheres per link [(link, centers (k,3) in the link frame, radii (k,))] (ce/link_radius.py);
        they replace the 10 skeleton points + r_link for the clearance term"""
        self.sph = [(ln, torch.as_tensor(c, dtype=torch.float32, device=self.dev)) for ln, c, _ in spheres]
        self._r = torch.cat([torch.as_tensor(r, dtype=torch.float32, device=self.dev) for _, _, r in spheres])

    def _sphere_points(self, q):
        ret = self.enc.chain.forward_kinematics(self.enc._full_q(q))
        P = []
        for ln, c in self.sph:
            M = ret[ln].get_matrix()                                    # (B, 4, 4)
            P.append((M[:, None, :3, :3] @ c[None, :, :, None])[..., 0] + M[:, None, :3, 3])
        return torch.cat(P, 1) @ self.enc.base_R.T                     # (B, S, 3), same base axes as _key_frames

    def set_radius(self, r):
        """arm radius: a float or one value per arm point (10)"""
        self.r_link = r
        self._r = torch.as_tensor(np.asarray(r, np.float32), device=self.dev)

    # ---------------------------------------------------------------- geometry of this arm
    def kin(self, q):
        """q (B,dof) -> ee position (B,3), r6 (B,6), unit elbow / wrist directions (B,3) x2, arm points (B,P,3)"""
        pos, r6 = self.enc._key_frames(q)
        S, E, W, T = pos["shoulder"], pos["elbow"], pos["wrist"], pos["ee"]
        uE = (E - S) / (E - S).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        uW = (W - S) / (W - S).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        s = torch.linspace(0, 1, 4, device=q.device)[None, :, None]
        if getattr(self, "sph", None):
            return T, r6, uE, uW, self._sphere_points(q)                                       # (B, S, 3)
        P = torch.cat([S[:, None] + s * (E - S)[:, None], E[:, None] + s[:, 1:] * (W - E)[:, None],
                       W[:, None] + (self.tcp_frac * s[:, 1:]) * (T - W)[:, None]], 1)           # (B, 10, 3)
        return T, r6, uE, uW, P

    def residual(self, q, tgt):
        T, r6, uE, uW, P = self.kin(q)
        r = [(T - tgt["p"]) / (self.tcp_mm / 1000.0), (r6 - tgt["r6"]) / self.rot_tol]
        if tgt.get("uE") is not None:
            if self.post_cmp == "project":
                if tgt.get("Pw") is not None:
                    e = torch.cat([uE - tgt["uE"], uW - tgt["uW"]], -1) * tgt["w"]          # whitened error (B, 6)
                    r += [self.c_post * (e @ tgt["Pw"].T)]
            elif self.post_cmp == "swivel":
                r += [self.c_post * (self.side(uE, uW) - self.side(tgt["uE"], uW))     # hint's side about the arm's axis
                      / math.sqrt(float(tgt["sE"]) ** 2 + self.sigma0 ** 2)]
            else:
                r += [self.c_post * (uE - tgt["uE"]) / math.sqrt(float(tgt["sE"]) ** 2 + self.sigma0 ** 2),
                      self.c_post * (uW - tgt["uW"]) / math.sqrt(float(tgt["sW"]) ** 2 + self.sigma0 ** 2)]
        if len(self.scene):
            sd = self.scene.sdf(P)
            r.append(torch.relu(self._r + self.clear - sd) / (self.col_mm / 1000.0))
        m = torch.minimum(q - self.lim_lo, self.lim_hi - q)
        m = torch.where(self.wrap[None], torch.full_like(m, 10.0), m)
        r.append(torch.relu(self.soft - m) / math.radians(1.0))
        d = q - tgt["q0"]
        d = torch.where(self.wrap[None], torch.atan2(torch.sin(d), torch.cos(d)), d)
        r.append(self.c_cont * d / math.radians(30.0))
        return torch.cat(r, 1)

    @staticmethod
    def posture_target(kv, sigma):
        """FR3 posture-head output -> direction targets. kv (6,) = [v_SE, v_SW] (normalised by the FR3 upper arm),
        sigma (2,) per key vector in the same units -> uE*, uW*, angular sigmas"""
        kv = torch.as_tensor(kv, dtype=torch.float32).reshape(6)
        vE, vW = kv[:3], kv[3:]
        nE, nW = vE.norm().clamp_min(1e-6), vW.norm().clamp_min(1e-6)
        s = torch.as_tensor(sigma, dtype=torch.float32).reshape(2)
        return dict(uE=vE / nE, uW=vW / nW, sE=float(s[0] / nE), sW=float(s[1] / nW))

    # ---------------------------------------------------------------- solve
    @torch.no_grad()
    def solve(self, q0, p, r6, posture=None, iters=None, dq_max=None):
        """q0 (dof,) current joints, p (3,), r6 (6,) intent, posture = posture_target(...) or None -> q (dof,)
        dq_max (dof,): what the arm can move in this control step -- the solution is searched INSIDE that box, so the
        result is the best TCP this step can reach (a far solution clipped later in joint space by a rate limiter
        would leave the TCP path: a joint-space straight line is not a TCP straight line)"""
        t0 = time.time()
        dev = self.dev
        q = torch.as_tensor(q0, dtype=torch.float32, device=dev).reshape(1, -1).clone()
        tgt = dict(p=torch.as_tensor(p, dtype=torch.float32, device=dev).reshape(1, 3),
                   r6=torch.as_tensor(r6, dtype=torch.float32, device=dev).reshape(1, 6), q0=q.clone())
        if posture is not None:
            tgt.update(uE=posture["uE"].to(dev)[None], uW=posture["uW"].to(dev)[None], sE=posture["sE"], sW=posture["sW"])
            if self.post_cmp == "project":
                wE = 1.0 / math.sqrt(float(posture["sE"]) ** 2 + self.sigma0 ** 2)
                wW = 1.0 / math.sqrt(float(posture["sW"]) ** 2 + self.sigma0 ** 2)
                tgt["w"] = torch.tensor([[wE] * 3 + [wW] * 3], dtype=torch.float32, device=dev)
        lo, hi = self.lo, self.hi
        if dq_max is not None:
            dm = torch.as_tensor(dq_max, dtype=torch.float32, device=dev).reshape(1, -1)
            lo, hi = torch.max(lo, q - dm), torch.min(hi, q + dm)
            hi = torch.max(hi, lo)
        q = torch.max(torch.min(q, hi), lo)
        eye = torch.eye(self.dof, device=dev)
        eps, mu = 1e-4, 1e-3
        proj = posture is not None and self.post_cmp == "project"
        if proj:
            tgt["Pw"] = self.null_projector(q, tgt)
        rr = self.residual(q, tgt)[0]; cost = float(rr @ rr); c_prev = cost
        for _ in range(iters or self.iters):
            if proj and _ > 0:                       # projector at the current iterate, constant inside the step
                tgt["Pw"] = self.null_projector(q, tgt)
                rr = self.residual(q, tgt)[0]; cost = float(rr @ rr)
            Rb = self.residual(torch.cat([q, q + eps * eye], 0), tgt)
            r = Rb[0]; J = ((Rb[1:] - r) / eps).T                          # (R, dof)
            H = J.T @ J; g = J.T @ r
            improved = False
            for _try in range(4):
                dq = -torch.linalg.solve(H + mu * (torch.diag(torch.diag(H)) + 1e-6 * eye), g)
                n = dq.abs().max()
                if n > self.max_step:
                    dq = dq * (self.max_step / n)
                qn = torch.max(torch.min(q + dq[None], hi), lo)
                rn = self.residual(qn, tgt)[0]; cn = float(rn @ rn)
                if cn < cost:
                    q, cost, rr = qn, cn, rn; mu = max(mu / 3, 1e-6); improved = True
                    break
                mu *= 4
            if not improved or cost < 1e-6 or (improved and c_prev - cost < self.rel_tol * c_prev):
                break
            c_prev = cost
        T, r6q, uE, uW, P = self.kin(q)
        sd = self.scene.sdf(P)[0] if len(self.scene) else torch.full((P.shape[1],), float("inf"))
        near = ""
        if len(self.scene):
            k = int(sd.argmin()); per = self.scene.sdf_each(P[0, k])
            near = f"{self.scene.names[int(per.argmin())] if self.scene.names else int(per.argmin())}@p{k}"
        self.last = dict(pos_mm=float((T[0] - tgt["p"][0]).norm()) * 1000, rot=float((r6q[0] - tgt["r6"][0]).norm()),
                         clear_mm=float((sd - self._r).min()) * 1000 if len(self.scene) else float("inf"),
                         elbow_deg=float(torch.rad2deg(torch.arccos((uE[0] @ tgt["uE"][0]).clamp(-1, 1))))
                         if posture is not None else float("nan"),
                         swivel_deg=float(torch.rad2deg(torch.arccos((self.side(uE, uW)[0] @ self.side(
                             tgt["uE"], uW)[0]).clamp(-1, 1)))) if posture is not None else float("nan"),  # arm's axis
                         wrist_deg=float(torch.rad2deg(torch.arccos((uW[0] @ tgt["uW"][0]).clamp(-1, 1))))
                         if posture is not None else float("nan"),
                         cost=cost, near=near, ms=(time.time() - t0) * 1000)
        return q[0]


    @torch.no_grad()
    def start(self, p, r6, seed, posture=None, n_seeds=24, steps=8, gen=None):
        """start pose for the intent (p, r6): several seeds (the arm's home pose with its base joint turned towards
        the target first, then random perturbations), each solved for `steps` x iters, the lowest-cost solution that
        reaches the position (< 3 mm) and keeps every arm point clear of the obstacles -> q (dof,) or None"""
        gen = gen or torch.Generator().manual_seed(0)
        seed = torch.as_tensor(seed, dtype=torch.float32).reshape(-1)
        T0 = self.kin(seed[None])[0][0]
        dyaw = math.atan2(float(p[1]), float(p[0])) - math.atan2(float(T0[1]), float(T0[0]))
        s0 = seed.clone(); s0[0] = s0[0] + math.atan2(math.sin(dyaw), math.cos(dyaw))
        seeds = [s0, seed] + [s0 + 0.6 * torch.randn(self.dof, generator=gen) for _ in range(n_seeds - 2)]
        best = None
        for q in seeds:
            q = torch.max(torch.min(q, self.hi), self.lo)
            for _ in range(steps):
                q = self.solve(q, p, r6, posture)
            L = self.last
            ok = L["pos_mm"] < 3.0 and L["clear_mm"] > 0.0
            if posture is not None and self.post_cmp == "project":
                key = (not ok, L["swivel_deg"], L["cost"])    # branches: the elbow side closest to the hint
            else:
                key = (not ok, L["cost"])
            if best is None or key < best[0]:
                best = (key, q.clone(), dict(L))
        self.last = best[2]
        return best[1] if not best[0][0] else None


# ---------------------------------------------------------------------------------------------- self test
if __name__ == "__main__":
    import argparse, os, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots_yaml", default=os.path.expanduser("~/cross_embody/configs/robots.yaml"))
    ap.add_argument("--root", default=os.path.expanduser("~/cross_embody"))
    ap.add_argument("--arms", nargs="+", default=["ur5e_menagerie", "kuka_iiwa14"])
    a = ap.parse_args()
    sys.path.insert(0, a.root)
    from fk_encoder.fk_encoder import FKEncoder
    import mujoco
    torch.manual_seed(0); rng = np.random.default_rng(0)
    for name in a.arms:
        enc = FKEncoder(name, a.robots_yaml, project_root=a.root)
        import yaml
        cfg = yaml.safe_load(open(a.robots_yaml))[name]
        from fk_encoder.fk_encoder import build_mjcf_robot_spec
        mm = build_mjcf_robot_spec(cfg, a.root).compile()
        lim = np.array([mm.jnt_range[j] for j in range(enc.arm_dof)])
        wrap = np.array([abs(l[1] - l[0]) > 2 * np.pi - 1e-3 for l in lim])
        seed = torch.tensor(cfg.get("ik_seed", np.zeros(enc.arm_dof)), dtype=torch.float32)
        # a table under the base and a cabinet-like box to the side
        scene = BoxScene(c=[[0.45, 0.0, -0.02], [0.45, 0.35, 0.06]], R=[np.eye(3)] * 2,
                         h=[[0.6, 0.6, 0.02], [0.2, 0.13, 0.06]])
        gc = GenericControl(enc, lim, wrap, scene)
        f0 = enc.forward(seed[None])[0]
        print(f"\n== {name} ({enc.arm_dof} dof)")
        # 1. reachable intents: FK of random joint configurations with the TCP in the table workspace, pointing down-ish
        lo_, hi_ = torch.tensor(lim[:, 0], dtype=torch.float32), torch.tensor(lim[:, 1], dtype=torch.float32)
        Q = lo_ + (hi_ - lo_) * torch.rand(20000, enc.arm_dof)
        Q = torch.where(torch.tensor(wrap)[None], torch.rand_like(Q) * 2 * np.pi - np.pi, Q)
        F = enc.forward(Q)
        ok = (F[:, 0] > 0.25) & (F[:, 0] < 0.65) & (F[:, 1].abs() < 0.3) & (F[:, 2] > 0.05) & (F[:, 2] < 0.35)
        _, _, _, _, Pq = gc.kin(Q)
        ok &= (scene.sdf(Pq) > gc._r + gc.clear).all(1)
        idx = torch.nonzero(ok)[:30, 0]
        print(f"  {int(ok.sum())} collision-free random configurations with the TCP over the table; testing {len(idx)}")
        res = []
        F0 = F[idx[0]].clone(); F0[:3] = torch.tensor([0.45, 0.0, 0.45])    # common start: above the table centre
        for i in idx:
            p, r6 = F[i, :3], F[i, 3:9]
            q = gc.start(F0[:3], F0[3:9], seed)        # collision-free start at the common start TCP, then
            if q is None:                              # 60 closed-loop control steps towards the intent
                res.append((np.nan, np.nan, np.nan, np.nan)); continue
            for k in range(60):
                q = gc.solve(q, q.new_tensor(p) if False else p, r6)
            res.append((gc.last["pos_mm"], gc.last["rot"], gc.last["clear_mm"], gc.last["ms"]))
        r = np.array(res); nf = int(np.isnan(r[:, 0]).sum()); r = r[~np.isnan(r[:, 0])]
        print(f"  (start pose found for {len(r)}/{len(r) + nf})")
        print(f"  reach: pos err median {np.median(r[:, 0]):.2f} mm (p90 {np.percentile(r[:, 0], 90):.1f}), rot {np.median(r[:, 1]):.3f}"
              f" (p90 {np.percentile(r[:, 1], 90):.3f}), min clearance {r[:, 2].min():.0f} mm, {np.median(r[:, 3]):.1f} ms/step")
        # 2. posture hint (7 dof): same TCP, the elbow target = this arm's own posture moved along the null space
        if enc.arm_dof >= 7:
            i = idx[0]; p, r6 = F[i, :3], F[i, 3:9]; q_ref = Q[i].clone()
            eps = 1e-4
            Fb = enc.forward(torch.cat([q_ref[None], q_ref[None] + eps * torch.eye(enc.arm_dof)]))[:, :9]
            J = ((Fb[1:] - Fb[0]) / eps).T
            nvec = torch.linalg.svd(J).Vh[-1]
            q_alt = q_ref + 0.7 * nvec
            for _ in range(30):
                q_alt = gc.solve(q_alt, p, r6)
            uE_ref = gc.kin(q_ref[None])[2][0]; uE_alt, uW_alt = gc.kin(q_alt[None])[2:4]
            ang0 = float(torch.rad2deg(torch.arccos((uE_ref @ uE_alt[0]).clamp(-1, 1))))
            print(f"  null-space posture 0.7 rad away: elbow {ang0:.1f} deg from the reference posture (same TCP, "
                  f"{gc.last['pos_mm']:.2f} mm)")
            for sig in (None, 0.002, 0.01, 0.05):
                post = None if sig is None else dict(uE=uE_alt[0], uW=uW_alt[0], sE=sig, sW=sig)
                q = q_ref.clone()
                for _ in range(60):
                    q = gc.solve(q, p, r6, post)
                uE = gc.kin(q[None])[2][0]
                off = float(torch.rad2deg(torch.arccos((uE @ uE_alt[0]).clamp(-1, 1))))
                print(f"  start at the reference posture, hint = the other posture, sigma {str(sig):5s}: elbow {off:5.1f} deg "
                      f"from the hint (moved {ang0 - off:+5.1f}), TCP err {gc.last['pos_mm']:.2f} mm")