import sys, numpy as np, torch, mujoco
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ce.link_radius import link_radii
XML = """<mujoco><worldbody><body name="base"><geom type="cylinder" size="0.08 0.05" contype="1"/>
 <body name="l1" pos="0 0 0.1"><joint name="j1" axis="0 0 1" range="-3 3"/><geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.04" contype="1"/>
  <body name="l2" pos="0 0 0.2"><joint name="j2" axis="0 1 0" range="-2 2"/><geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.06" contype="1"/>
   <body name="l3" pos="0.4 0 0"><joint name="j3" axis="0 1 0" range="-2 2"/><geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.05" contype="1"/>
    <body name="l4" pos="0.35 0 0"><joint name="j4" axis="0 1 0" range="-2 2"/><geom type="box" size="0.03 0.03 0.03" pos="0.05 0 0" contype="1"/>
     <body name="hand" pos="0.15 0 0"><geom type="box" size="0.02 0.08 0.02" contype="1"/></body>
</body></body></body></body></body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(XML)
B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
class Arm: pass
arm = Arm(); arm.qadr = np.arange(4); arm.lim = np.array([[-3,3],[-2,2],[-2,2],[-2,2]]); arm.wrap = np.zeros(4,bool)
arm.robot_b = {B(n) for n in ("base","l1","l2","l3","l4","hand")}; arm.grip_b = {B("hand")}
d = mujoco.MjData(m)
class GC:
    tcp_frac = 0.5
    def kin(self, q):
        d.qpos[:] = q[0].numpy(); mujoco.mj_kinematics(m, d)
        S, E, W = d.xpos[B("l2")], d.xpos[B("l3")], d.xpos[B("l4")]; T = d.xpos[B("hand")]
        s = np.linspace(0,1,4)[:,None]
        P = np.vstack([S + s*(E-S), E + s[1:]*(W-E), W + 0.5*s[1:]*(T-W)])
        return None, None, None, None, torch.tensor(P[None])
r10, info = link_radii(m, arm, GC(), n_samples=50)
print(info["segments"], info["bodies"]); print(np.round(r10, 3))
assert abs(info["segments"]["SE"] - 60) < 3 and abs(info["segments"]["EW"] - 50) < 15, info
print("OK")
