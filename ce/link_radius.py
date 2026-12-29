"""
Per-point arm radius for the generic control layer, from the arm model's OWN collision geometry.

The layer checks 10 points on the arm skeleton (shoulder -> elbow: 4, elbow -> wrist: 3, wrist -> TCP: 3, the last
part scaled by tcp_frac). A fixed 6 cm radius is too thin for FR3 / KUKA (real 11-13 cm) and too thick for UR5e.

Method (any arm, nothing task-specific):
  1. random joint configurations inside the limits
  2. every collision geom of the arm's links -- gripper / hand bodies and the bodies below the shoulder key link
     (base, link1: they hardly move) excluded -- as surface points: mesh vertices, or points on the primitive's surface
  3. each point -> distance to the nearest of the three skeleton segments S-E, E-W, W-T (full length to the TCP)
  4. radius of a segment = the given quantile (default: max) of its distances over all samples
  5. per-point radius: interior points take their segment's radius, joints (E, W) the larger of the two segments

Skeleton from the arm's FK encoder (base frame), geoms from MuJoCo (world frame): the encoder points are moved into
the world with the pose of the arm's root body.

usage (inside an eval, after SimArm and GenericControl exist):
    from ce.link_radius import link_radii
    r10, info = link_radii(m, arm, gc)          # gc.kin gives the skeleton
    gc.set_radius(r10)
or from the command line:  python ce/link_radius.py --robot ur5e_menagerie
"""
import numpy as np
import torch


def _ancestors(m, b):
    out = []
    while b > 0:
        out.append(b); b = int(m.body_parentid[b])
    return out


def _geom_points(m, d, g, n_prim=64, rng=None):
    """surface points of geom g in the world (mesh vertices; primitives sampled)"""
    import mujoco
    R, p, t, sz = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], int(m.geom_type[g]), m.geom_size[g]
    T = mujoco.mjtGeom
    if t == int(T.mjGEOM_MESH):
        mid = int(m.geom_dataid[g]); a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        v = m.mesh_vert[a:a + n]
        if len(v) > 600:
            v = v[rng.choice(len(v), 600, replace=False)]
        return p + v @ R.T
    u = rng.normal(size=(n_prim, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    if t == int(T.mjGEOM_SPHERE):
        loc = u * sz[0]
    elif t in (int(T.mjGEOM_CAPSULE), int(T.mjGEOM_CYLINDER)):
        z = rng.uniform(-sz[1], sz[1], n_prim)
        uv = u[:, :2] / np.maximum(np.linalg.norm(u[:, :2], axis=1, keepdims=True), 1e-9)
        loc = np.column_stack([uv * sz[0], z])
        if t == int(T.mjGEOM_CAPSULE):                     # caps
            loc = np.vstack([loc, u * sz[0] + [0, 0, sz[1]], u * sz[0] - [0, 0, sz[1]]])
    elif t == int(T.mjGEOM_BOX):
        loc = rng.uniform(-1, 1, (n_prim, 3)) * sz[:3]
        k = rng.integers(0, 3, n_prim); loc[np.arange(n_prim), k] = np.sign(loc[np.arange(n_prim), k] + 1e-12) * sz[k]
    elif t == int(T.mjGEOM_ELLIPSOID):
        loc = u * sz[:3]
    else:
        return np.zeros((0, 3))
    return p + loc @ R.T


def _seg_dist(x, a, b):
    """distance of points x (n,3) to segment a-b"""
    ab = b - a; L2 = max(float(ab @ ab), 1e-12)
    t = np.clip((x - a) @ ab / L2, 0.0, 1.0)
    return np.linalg.norm(x - (a + t[:, None] * ab), axis=1)


class ArmView:
    """what link_radii needs from an arm: bodies, joint addresses, limits"""
    def __init__(self, m, root_body, qadr, lim, wrap=None, grip_b=()):
        import mujoco
        root = root_body if isinstance(root_body, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_body)
        if root < 0:
            raise ValueError(f"no body {root_body}")
        self.robot_b = {b for b in range(m.nbody) if b == root or root in _ancestors(m, b)}
        self.grip_b, self.qadr = set(grip_b), np.asarray(qadr)
        self.lim = np.asarray(lim, np.float64).reshape(len(self.qadr), 2)
        self.wrap = np.zeros(len(self.qadr), bool) if wrap is None else np.asarray(wrap, bool)


def apply_auto(m, arm, gc, log=print, **kw):
    """measure the per-point radius of this arm and set it on the control layer"""
    r10, info = link_radii(m, arm, gc, **kw)
    gc.set_radius(r10)
    log(f"[control] arm radius from the model's collision geometry [mm]: {info['segments']} "
        f"({info['n_geoms']} geoms)")
    return r10, info


def link_radii(m, arm, gc, n_samples=200, quantile=1.0, seed=0, extra_excluded=()):
    """-> (r10 numpy (10,), info dict). arm: decision_core.arm_io.SimArm (robot_b, grip_b, qadr, lim, wrap);
    gc: GenericControl of this arm (its kin() is the skeleton the layer uses)."""
    import mujoco
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    names = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
    robot_b = set(arm.robot_b)
    root = min(robot_b, key=lambda b: len(_ancestors(m, b)))            # the arm's base body
    # bodies below the shoulder key link (base / link1): the body that holds the first two arm joints' children
    jb = [int(m.jnt_bodyid[np.where(m.jnt_qposadr == a)[0][0]]) for a in arm.qadr]
    lower = {root} | set(_ancestors(m, jb[0])) & robot_b | {jb[0]}          # base ... body of joint 1
    skip = set(arm.grip_b) | lower | {b for b in robot_b if names(b).startswith(("hand", "arm_grip", "grip_"))} \
        | set(extra_excluded)
    geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in robot_b and int(m.geom_bodyid[g]) not in skip
             and (m.geom_contype[g] | m.geom_conaffinity[g])]
    if not geoms:
        raise RuntimeError("no arm collision geoms found")
    lo, hi = arm.lim[:, 0], arm.lim[:, 1]
    D = {"SE": [], "EW": [], "WT": []}
    tf = gc.tcp_frac
    for i in range(n_samples):
        q = lo + (hi - lo) * rng.random(len(lo))
        q = np.where(arm.wrap, rng.uniform(-np.pi, np.pi, len(lo)), q)
        d.qpos[:] = m.qpos0; d.qpos[arm.qadr] = q
        mujoco.mj_kinematics(m, d)
        with torch.no_grad():
            _, _, _, _, P = gc.kin(torch.tensor(q[None], dtype=torch.float32))
        P = P[0].double().numpy()
        Rb, pb = d.xmat[root].reshape(3, 3), d.xpos[root]
        P = pb + P @ Rb.T                                                   # base frame -> world
        S, E, W = P[0], P[3], P[6]
        Tt = W + (P[9] - W) / max(tf, 1e-6) if tf > 0 else None           # full W->T
        X = np.vstack([_geom_points(m, d, g, rng=rng) for g in geoms])
        segs = {"SE": (S, E), "EW": (E, W)}
        if Tt is not None:
            segs["WT"] = (W, Tt)
        dist = np.stack([_seg_dist(X, a, b) for a, b in segs.values()], 1)
        k = dist.argmin(1)
        for j, nm in enumerate(segs):
            if (k == j).any():
                D[nm].append(dist[k == j, j])
    r = {nm: float(np.quantile(np.concatenate(v), quantile)) if v else 0.0 for nm, v in D.items()}
    if not D["WT"]:
        r["WT"] = r["EW"]
    r10 = np.array([r["SE"]] * 3 + [max(r["SE"], r["EW"])] + [r["EW"]] * 2 + [max(r["EW"], r["WT"])]
                   + [r["WT"]] * 3, np.float32)
    info = dict(segments={k: round(v * 1000, 1) for k, v in r.items()}, n_geoms=len(geoms),
                bodies=sorted({names(int(m.geom_bodyid[g])) for g in geoms}), quantile=quantile)
    return r10, info


# ======================================================================================== collision spheres
def fit_spheres(m, arm, enc, prefix="arm_", per_m=20.0, max_per_link=8, pad=0.005, seed=0, q=None):
    """Collision spheres per arm link, from the MuJoCo model's collision geoms, expressed in the FK encoder's link
    frames (so they move with enc.chain.forward_kinematics). Links below the shoulder joint and the gripper / hand
    are not included (same exclusions as link_radii).
    -> list of (link_name, centers (k,3) in that link's frame, radii (k,)), info"""
    import mujoco
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
    robot_b = set(arm.robot_b)
    root = min(robot_b, key=lambda b: len(_ancestors(m, b)))
    jb = [int(m.jnt_bodyid[np.where(m.jnt_qposadr == a)[0][0]]) for a in arm.qadr]
    lower = {root} | (set(_ancestors(m, jb[0])) & robot_b) | {jb[0]}
    skip = set(arm.grip_b) | lower | {b for b in robot_b if name(b).startswith(("hand", "arm_grip", "grip_"))}
    q = np.asarray(arm.seed if q is None and hasattr(arm, "seed") else
                   (q if q is not None else arm.lim.mean(1)), np.float64)
    d.qpos[:] = m.qpos0; d.qpos[arm.qadr] = q
    mujoco.mj_kinematics(m, d)
    with torch.no_grad():
        ret = enc.chain.forward_kinematics(enc._full_q(torch.tensor(q[None], dtype=enc.dtype)))
    Rb, pb = d.xmat[root].reshape(3, 3), d.xpos[root]
    baseR = enc.base_R.double().numpy()
    links = set(ret.keys())
    out, info = [], {}
    by_body = {}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b in robot_b and b not in skip and (m.geom_contype[g] | m.geom_conaffinity[g]):
            by_body.setdefault(b, []).append(g)
    for b, gs in sorted(by_body.items()):
        ln = name(b)
        ln = ln[len(prefix):] if ln.startswith(prefix) and ln[len(prefix):] in links else ln
        if ln not in links:
            raise RuntimeError(f"body {name(b)} has no link '{ln}' in the FK chain ({sorted(links)})")
        X = np.vstack([_geom_points(m, d, g, n_prim=600, rng=rng) for g in gs])
        xb = (X - pb) @ Rb                                   # world -> arm base (MuJoCo root frame)
        raw = xb @ baseR                                     # -> FK chain coordinates (base_R undone)
        M = ret[ln].get_matrix()[0].double().numpy()
        loc = (raw - M[:3, 3]) @ M[:3, :3]                   # -> the link's own frame
        axis = np.linalg.svd(loc - loc.mean(0), full_matrices=False)[2][0]     # principal axis of the link
        t = (loc - loc.mean(0)) @ axis
        ext = float(np.ptp(t))
        k = int(np.clip(np.ceil(ext * per_m), 1, max_per_link))
        edges = np.linspace(t.min(), t.max(), k + 1)
        lab = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, k - 1)   # slabs along the axis
        C = np.zeros((k, 3)); r = np.zeros(k)
        for j in range(k):
            Xj = loc[lab == j]
            if len(Xj):
                C[j] = 0.5 * (Xj.min(0) + Xj.max(0))                              # bounding-box centre of the slab
                r[j] = np.linalg.norm(Xj - C[j], axis=1).max() + pad              # pad: primitives are sampled
        keep = r > 0
        out.append((ln, C[keep].astype(np.float32), r[keep].astype(np.float32)))
        info[ln] = dict(n=int(keep.sum()), r_mm=[round(float(x) * 1000) for x in r[keep]])
    return out, info


def apply_spheres(m, arm, gc, log=print, **kw):
    """fit collision spheres for this arm and give them to the control layer"""
    sph, info = fit_spheres(m, arm, gc.enc, **kw)
    gc.set_spheres(sph)
    n = sum(len(c) for _, c, _ in sph)
    log(f"[control] arm collision spheres from the model's collision geometry: {n} spheres on {len(sph)} links, "
        f"radius {min(min(r) for _, _, r in sph) * 1000:.0f}-{max(max(r) for _, _, r in sph) * 1000:.0f} mm")
    return sph, info


if __name__ == "__main__":
    import argparse
    import os
    import sys
    R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "decision_core"))
    sys.path.insert(0, os.path.join(R, "fr3_pick_gen", "scripts"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="fr3")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--quantile", type=float, default=1.0)
    a = ap.parse_args()
    os.environ.setdefault("TASK", "pp")
    import mujoco
    from decision_core.arm_io import SimArm, robot_entry
    from decision_core.generic_control import GenericControl
    if a.robot == "fr3":
        import build_scene as BS
        m = BS.build_model()
    else:
        os.environ["NEW_ARM"] = robot_entry(a.robot)
        import build_scene_arm as BA
        m = BA.build_model()
    d = mujoco.MjData(m)
    arm = SimArm(m, d, a.robot, "cpu", verbose=False)
    enc = arm.enc
    gc = GenericControl(enc, arm.lim, arm.wrap, None, tcp_frac=0.5)
    r10, info = link_radii(m, arm, gc, a.samples, a.quantile)
    print(f"[{a.robot}] segment radius [mm] {info['segments']}  ({info['n_geoms']} geoms on {info['bodies']})")
    print("  per point [m]: " + " ".join(f"{x:.3f}" for x in r10))
    sph, sinfo = fit_spheres(m, arm, enc)
    print(f"  collision spheres ({sum(v['n'] for v in sinfo.values())}): " +
          "  ".join(f"{k}: {v['r_mm']}" for k, v in sinfo.items()))
