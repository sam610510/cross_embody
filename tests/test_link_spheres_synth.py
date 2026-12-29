"""Synthetic test of the collision-sphere fit: a 4-joint arm with OFFSET links (UR-like). Spheres must cover every
collision-surface point of the links at random joint configurations, and stay much tighter than one capsule."""
import os
import sys

import mujoco
import numpy as np
import pytorch_kinematics as pk
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ce.link_radius import ArmView, _geom_points, fit_spheres  # noqa: E402
from decision_core.generic_control import GenericControl  # noqa: E402
from fk_encoder.fk_encoder import _patch_pk_mjcf  # noqa: E402
_patch_pk_mjcf()

XML = """<mujoco><worldbody><body name="base"><geom type="cylinder" size="0.08 0.05"/>
 <body name="l1" pos="0 0 0.1"><joint name="j1" axis="0 0 1" range="-3 3"/><geom type="capsule" fromto="0 0 0 0 0 0.15" size="0.05"/>
  <body name="l2" pos="0 0.14 0.15"><joint name="j2" axis="0 1 0" range="-2 2"/><geom type="capsule" fromto="0 0 0 0.42 0 0" size="0.055"/>
   <body name="l3" pos="0.42 -0.13 0"><joint name="j3" axis="0 1 0" range="-2.5 2.5"/><geom type="capsule" fromto="0 0 0 0.39 0 0" size="0.045"/>
    <body name="l4" pos="0.39 0 0"><joint name="j4" axis="0 1 0" range="-2 2"/><geom type="cylinder" size="0.045 0.05" pos="0 0.1 0" euler="90 0 0"/>
     <body name="tcp" pos="0 0.2 0"/>
</body></body></body></body></body></worldbody></mujoco>"""


class Enc:
    def __init__(self):
        self.chain = pk.build_chain_from_mjcf(XML).to(dtype=torch.float32)
        self.dtype, self.arm_dof, self.base_R = torch.float32, 4, torch.eye(3)
        self.key = {"shoulder": "l2", "elbow": "l3", "wrist": "l4", "ee": "tcp"}

    def _full_q(self, q):
        return q

    def _key_frames(self, q):
        ret = self.chain.forward_kinematics(q)
        pos = {k: ret[v].get_matrix()[:, :3, 3] for k, v in self.key.items()}
        M = ret["tcp"].get_matrix()
        return pos, torch.cat([M[:, :3, 0], M[:, :3, 1]], 1)


def main():
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
    B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    arm = ArmView(m, "base", np.arange(4), [[-3, 3], [-2, 2], [-2.5, 2.5], [-2, 2]])
    enc = Enc()
    sph, info = fit_spheres(m, arm, enc, prefix="")
    print("spheres:", info)
    gc = GenericControl(enc, arm.lim, None, None); gc.set_spheres(sph)
    rng = np.random.default_rng(3); worst = 0.0
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in (B("l2"), B("l3"), B("l4"))]
    for _ in range(30):
        q = arm.lim[:, 0] + (arm.lim[:, 1] - arm.lim[:, 0]) * rng.random(4)
        d.qpos[:] = q; mujoco.mj_kinematics(m, d)
        X = np.vstack([_geom_points(m, d, g, n_prim=200, rng=rng) for g in geoms])
        with torch.no_grad():
            P = gc.kin(torch.tensor(q[None], dtype=torch.float32))[4][0].numpy()
        r = gc._r.numpy()
        out = (np.linalg.norm(X[:, None] - P[None], axis=-1) - r[None]).min(1)   # <= 0: inside some sphere
        worst = max(worst, float(out.max()))
    print(f"worst uncovered distance over 30 configurations: {worst * 1000:.2f} mm; max radius {r.max() * 1000:.0f} mm")
    assert worst < 1e-3 and r.max() < 0.12
    print("OK")


if __name__ == "__main__":
    main()
