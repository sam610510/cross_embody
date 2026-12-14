"""Robotiq 2F-140 -> MuJoCo, from the URDF already in the project (no ROS needed).
    cd ~/cross_embody && python make_2f140_mjcf.py            # -> mujoco_menagerie/robotiq_2f140/2f140.xml
Takes everything below `tool0` in urdfs/ur5e_2f140/ur5e_2f140.urdf (adapter + 2F-140), so the gripper's root frame is
the UR flange frame (z out of the flange) like menagerie's 2f85 at `attachment_site`. Adds what URDF cannot say:
 - the mimic joints (4-bar linkage) as joint equalities
 - `fingers_actuator`, ctrl 0 (open) .. 255 (closed), same interface as the 2F-85 model
 - site `pinch` = grasp centre between the pads when they are 5 cm apart (the cube), on the base link
 - no self-collision inside the gripper, high friction on the pads
Prints the flange->pinch and flange->fingertip distances to compare with the real TCP (0.2499 m)."""
import argparse, os, shutil, xml.etree.ElementTree as ET
import numpy as np, mujoco

R = os.path.expanduser("~/cross_embody")
ap = argparse.ArgumentParser()
ap.add_argument("--urdf", default=os.path.join(R, "urdfs/ur5e_2f140/ur5e_2f140.urdf"))
ap.add_argument("--pkg", default=os.path.join(R, "third_party/ros2_robotiq_gripper/robotiq_description"),
                help="where package://robotiq_description points to")
ap.add_argument("--root", default="tool0", help="the URDF link the gripper hangs from (its frame = the MJCF root)")
ap.add_argument("--out", default=os.path.join(R, "mujoco_menagerie/robotiq_2f140"))
ap.add_argument("--cube", type=float, default=0.05, help="pad gap that defines the pinch site [m]")
ap.add_argument("--pinch", choices=["tip", "pads"], default="tip",
                help="tip: pinch placed so that, with the pinch at the cube centre, the fingertips stay --clear above the "
                     "table (like the Franka hand / 2F-85); pads: the pads' centre (fingertips go below the cube)")
ap.add_argument("--clear", type=float, default=0.005, help="fingertip height above the table when grasping [m]")
ap.add_argument("--kp", type=float, default=20.0, help="position gain of the driver joint [Nm/rad]")
ap.add_argument("--fmax", type=float, default=5.0, help="max driver torque [Nm]")
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "assets"), exist_ok=True)

U = ET.parse(a.urdf).getroot()
links = {l.get("name"): l for l in U.findall("link")}
joints = U.findall("joint")
kids = {}
for j in joints:
    kids.setdefault(j.find("parent").get("link"), []).append(j)
sub_l, sub_j, todo = [], [], [a.root]                         # the subtree below the root link
while todo:
    p = todo.pop()
    for j in kids.get(p, []):
        c = j.find("child").get("link"); sub_j.append(j); sub_l.append(c); todo.append(c)
if not sub_j:
    raise SystemExit(f"nothing below link '{a.root}' in {a.urdf}")
print(f"gripper subtree below '{a.root}': {len(sub_l)} links, {len(sub_j)} joints")

# meshes: package:// -> copied into assets/ with a unique name; .dae (not read by MuJoCo) -> the collision .stl
def resolve(fn):
    if fn.startswith("package://"):
        pkg, rest = fn[len("package://"):].split("/", 1)
        if pkg != "robotiq_description":
            raise SystemExit(f"unknown package {pkg} in {fn}")
        fn = os.path.join(a.pkg, rest)
    if fn.lower().endswith(".dae"):
        alt = fn.replace("/visual/", "/collision/")[:-4] + ".stl"
        if not os.path.exists(alt):
            raise SystemExit(f"{fn}: .dae is not supported by MuJoCo and no {alt}")
        fn = alt
    if not os.path.exists(fn):
        raise SystemExit(f"mesh not found: {fn}")
    parts = fn.split(os.sep); name = "_".join(parts[-3:])        # e.g. visual_2f_140_x.stl -> unique
    shutil.copy(fn, os.path.join(a.out, "assets", name)); return name


robot = ET.Element("robot", name="robotiq_2f140")
mj = ET.SubElement(robot, "mujoco")
ET.SubElement(mj, "compiler", meshdir=os.path.join(a.out, "assets"), balanceinertia="true", discardvisual="false",
              fusestatic="false", strippath="false")
ET.SubElement(robot, "link", name="grip_root")
mimic, limits = [], {}
for ln in sub_l:
    l = links[ln]
    for m in l.iter("mesh"):
        m.set("filename", resolve(m.get("filename")))
    robot.append(l)
for j in sub_j:
    if j.find("parent").get("link") == a.root:
        j.find("parent").set("link", "grip_root")
    mm = j.find("mimic")
    if mm is not None:
        mimic.append((j.get("name"), mm.get("joint"), float(mm.get("multiplier", 1)), float(mm.get("offset", 0))))
        j.remove(mm)
    lim = j.find("limit")
    if lim is not None:
        limits[j.get("name")] = (float(lim.get("lower", 0)), float(lim.get("upper", 0)))
    robot.append(j)
src = os.path.join(a.out, "_src.urdf"); ET.ElementTree(robot).write(src)
m0 = mujoco.MjModel.from_xml_path(src)
raw = os.path.join(a.out, "_raw.xml"); mujoco.mj_saveLastXML(raw, m0)
leaders = [x[1] for x in mimic]
driver = max(set(leaders), key=leaders.count) if leaders else None
print("mimic joints:", [(f, l, mu, o) for f, l, mu, o in mimic], "| driver:", driver, limits.get(driver))
if driver is None:
    raise SystemExit("no <mimic> in the URDF: cannot tell the linkage")
qmax = limits[driver][1]

spec = mujoco.MjSpec.from_file(raw)
spec.compiler.meshdir = "assets"
for b_ in spec.bodies:                                        # build_mjcf_robot_spec adds its own body 'tcp'
    if b_.name == "tcp":
        b_.name = "urdf_tcp"; print("renamed URDF body 'tcp' -> 'urdf_tcp'")
for f, l, mu, o in mimic:                                     # follower = offset + multiplier * leader
    e = spec.add_equality(); e.type = mujoco.mjtEq.mjEQ_JOINT; e.objtype = mujoco.mjtObj.mjOBJ_JOINT
    e.name1, e.name2 = f, l; d = np.zeros(len(e.data)); d[0], d[1] = o, mu; e.data = d
    e.solref = [0.005, 1.0]; e.name = f"mimic_{f}"
def setv(obj, attr, v):                                       # scalar in older MuJoCo, a short vector in newer ones
    try:
        setattr(obj, attr, v)
    except TypeError:
        cur = np.asarray(getattr(obj, attr), float); cur[:] = 0; cur[0] = v; setattr(obj, attr, cur)


for jn in [x[0] for x in mimic] + [driver]:
    jj = spec.joint(jn); setv(jj, "damping", 0.1); setv(jj, "armature", 0.001)
act = spec.add_actuator(); act.name = "fingers_actuator"; act.target = driver
act.trntype = mujoco.mjtTrn.mjTRN_JOINT; act.gaintype = mujoco.mjtGain.mjGAIN_FIXED; act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
g = np.zeros(len(act.gainprm)); g[0] = a.kp * qmax / 255.0; act.gainprm = g
b = np.zeros(len(act.biasprm)); b[1], b[2] = -a.kp, -0.2 * a.kp * 0.1; act.biasprm = b
act.ctrlrange = [0, 255]; act.ctrllimited = 1; act.forcerange = [-a.fmax, a.fmax]; act.forcelimited = 1
bodies = [b_.name for b_ in spec.bodies if b_.name and b_.name != "world"]
for i in range(len(bodies)):                                  # no contacts inside the gripper
    for k in range(i + 1, len(bodies)):
        ex = spec.add_exclude(); ex.bodyname1, ex.bodyname2 = bodies[i], bodies[k]
pads = [n for n in bodies if "pad" in n]
for gg in spec.geoms:
    bn = gg.parent.name if hasattr(gg, "parent") and gg.parent is not None else ""
    if bn in pads:
        gg.friction = [1.5, 0.005, 0.0001]; gg.priority = 1
if len(pads) != 2:
    print("!! expected 2 pad bodies, found", pads)

# pinch site: grasp centre when the pads are a.cube apart (bisection on the driver angle)
m = spec.compile(); d = mujoco.MjData(m)
jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
pid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p) for p in pads]


def pose(q):
    d.qpos[:] = 0; d.qpos[m.jnt_qposadr[jid(driver)]] = q
    for f, l, mu, o in mimic:
        d.qpos[m.jnt_qposadr[jid(f)]] = o + mu * q
    mujoco.mj_kinematics(m, d)
    return d.xpos[pid[0]].copy(), d.xpos[pid[1]].copy()


gap = lambda q: np.linalg.norm(np.subtract(*pose(q)))
lo, hi = 0.0, qmax
open_gap, closed_gap = gap(lo), gap(hi)
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if gap(mid) > a.cube else (lo, mid)
q_grasp = 0.5 * (lo + hi)
p0, p1 = pose(q_grasp); c = 0.5 * (p0 + p1)


def tip_z():                                                  # farthest gripper point along the flange z (current pose)
    z = 0.0
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
            mi = m.geom_dataid[gi]; v = m.mesh_vert[m.mesh_vertadr[mi]: m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
        elif m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_BOX:
            v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[gi]
        else:
            continue
        w = (d.geom_xmat[gi].reshape(3, 3) @ v.T).T + d.geom_xpos[gi]; z = max(z, w[:, 2].max())
    return z


pose(q_grasp); tz = tip_z(); c_pads = c.copy()
if a.pinch == "tip":                                          # cube centre = cube/2 above the table; tips `clear` above it
    c = np.array([c[0], c[1], tz - (a.cube / 2 - a.clear)])
print(f"at the grasp (pads {a.cube * 1000:.0f} mm apart): pads' centre {c_pads[2] * 1000:.1f} mm, fingertips {tz * 1000:.1f} mm "
      f"from the flange -> pinch ({a.pinch}) at {c[2] * 1000:.1f} mm")
pose(q_grasp)
base = [b_ for b_ in bodies if "base_link" in b_ and "140" in b_] or [bodies[0]]
bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, base[0])
local = d.xmat[bid].reshape(3, 3).T @ (c - d.xpos[bid])
spec.body(base[0]).add_site(name="pinch", pos=local.tolist(), size=[0.005, 0.005, 0.005], rgba=[1, 0, 0, 1], group=5)
mc = spec.compile(); dc = mujoco.MjData(mc); mujoco.mj_kinematics(mc, dc)
xml = os.path.join(a.out, "2f140.xml"); open(xml, "w").write(spec.to_xml())
print(f"\npad centre gap: open {open_gap * 1000:.1f} mm, closed {closed_gap * 1000:.1f} mm (pads' centres, not the stroke)")
print(f"pinch (pads {a.cube * 1000:.0f} mm apart) at driver {0.5 * (lo + hi):.3f} rad: "
      f"{np.round(c * 1000, 1)} mm from the flange (|z| = {abs(c[2]) * 1000:.1f} mm)")
# fingertip: the farthest gripper vertex along z when closed (compare with the real TCP 0.2499 m)
pose(qmax); zmax = 0.0
for gi in range(m.ngeom):
    if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
        mi = m.geom_dataid[gi]; v = m.mesh_vert[m.mesh_vertadr[mi]: m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
        w = (d.geom_xmat[gi].reshape(3, 3) @ v.T).T + d.geom_xpos[gi]; zmax = max(zmax, w[:, 2].max())
    elif m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_BOX:
        h = m.geom_size[gi]; v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
        w = (d.geom_xmat[gi].reshape(3, 3) @ v.T).T + d.geom_xpos[gi]; zmax = max(zmax, w[:, 2].max())
print(f"closed fingertip: {zmax * 1000:.1f} mm from the flange along z   (real TCP measured 249.9 mm)")
print("saved ->", xml)

# attach test on the menagerie UR5e
ur = mujoco.MjSpec.from_file(os.path.join(R, "mujoco_menagerie/universal_robots_ur5e/ur5e.xml"))
gr = mujoco.MjSpec.from_file(xml)
for k in list(ur.keys):
    ur.delete(k)
for k in list(gr.keys):
    gr.delete(k)
ur.attach(gr, prefix="grip_", site=ur.site("attachment_site")); mu_ = ur.compile()
print(f"attach test on ur5e.xml OK: nq={mu_.nq} nu={mu_.nu} neq={mu_.neq}")