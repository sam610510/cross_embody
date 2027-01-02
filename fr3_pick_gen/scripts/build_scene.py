"""
Builds the FR3 + Franka Hand + D435i + table + object scene entirely in
Python via mujoco.MjSpec, instead of hand-writing a merged MJCF file.

Why MjSpec.attach() instead of <include>/<attach> in raw XML:
  - fr3.xml ends at a bare <site name="attachment_site"/> with no gripper;
    the hand has to be composed onto it.
  - hand.xml and d435i.xml are each a full standalone <mujoco> document
    (their own <asset>, <default>, <worldbody> root) -- XML <include> can't
    drop a whole such document inside a <body> in a different file, but
    MjSpec.attach() is the officially supported way to compose exactly
    this (arm + gripper + sensor) from separate menagerie models.
  - Verified against this environment's installed mujoco: attach() returns
    an MjsFrame; joints/actuators/tendons from the attached model are
    automatically renamed with the given prefix (checked: hand.xml's
    "actuator8" -> "hand_actuator8", "finger_joint1" -> "hand_finger_joint1").

Run this file directly to write out the assembled scene as XML (for
inspection / version control) to OUT_XML_PATH. generate_fr3_expert_data.py
imports build_model() directly instead of loading that XML back in, so the
XML file is a debug artifact, not the source of truth.
"""

import os
from pathlib import Path

import numpy as np
import mujoco

from camera_mount import (camera_world_pos, fixed_tilt_yaw_quat, LOOK_AT, D435_FOVY_DEG,
                           CAM_TILT_DEG, CAM_YAW_DEG,
                           TABLE_LENGTH, TABLE_WIDTH, ROBOT_EDGE_X)

# ============================== CONFIG ====================================

# EDIT ME: your mujoco_menagerie clone location.
MENAGERIE_DIR = os.path.expanduser("~/cross_embody/mujoco_menagerie")
FR3_XML = f"{MENAGERIE_DIR}/franka_fr3/fr3.xml"
HAND_XML = f"{MENAGERIE_DIR}/franka_emika_panda/hand.xml"
D435I_XML = f"{MENAGERIE_DIR}/realsense_d435i/d435i.xml"

OUT_XML_PATH = Path(os.path.expanduser(
    "~/cross_embody/fr3_pick_gen/assets/fr3_pick_scene.xml"))

# ------------------------------------------------------------------ REAL LAB (REAL_SCENE=1)
# The UR5e lab: table 2026-11-24, cameras re-calibrated 2026-12-13 (frame W = this scene's world: robot base at the origin, work area along
# +x, table top z = 0; the real pendant base frame is W rotated by -90 deg about z, i.e. q1_sim = q1_real + 90 deg).
#   table : 60 x 60 cm, a diamond in W (rotated 45 deg), centre (0.280, 0.001); the robot stands on its own stand
#   camA / camB : the two PW310P webcams, pose and fovy from the PnP / intrinsic calibration (1280x720; full quaternion, camA roll 4.3 deg)
# Everything else (cube, tape, lights, floor) is as in the FR3 scene. REAL_SCENE=0 (default) = the old scene, unchanged.
REAL = os.environ.get("REAL_SCENE", "0") == "1"
REAL_TABLE_CENTER = np.array([0.280, 0.001])
REAL_TABLE_SIDE = 0.60
REAL_TABLE_YAW_DEG = 45.0
REAL_CAMS = {      # name: position, look-at point on the table (z = 0), vertical fov [deg], MuJoCo quat (w x y z) in W
    "camA": ([0.6398, 0.3984, 0.5913], [0.3415, 0.0459, 0.0], 40.12, [0.35816, 0.10046, 0.30958, 0.87509]),
    "camB": ([0.6533, -0.3485, 0.5949], [0.3361, -0.0266, 0.0], 39.50, [0.87374, 0.29630, 0.11842, 0.36709]),
}   # re-calibrated 2026-12-13 (cameras moved beyond the far table edges); 11-24 poses: camA ([0.2948, 0.4114, 0.5103],
#     look [0.2854, -0.0799, 0], fovy 40.63), camB ([0.2794, -0.4487, 0.5507], look [0.2839, 0.1215, 0], fovy 39.42)
REAL_BASE_EDGE = 0.10     # base origin to each near table edge [m] (measured 2026-12-13)
REAL_USABLE_XY = (0.30, 0.47, -0.17, 0.17)   # on the table with a 4 cm margin, both cameras see it, brain range


def on_table(x, y, margin=0.04):
    """True if (x, y) is at least `margin` [m] inside the table edge (real diamond table, or the old rectangle)."""
    if REAL:
        c, s = np.cos(np.radians(REAL_TABLE_YAW_DEG)), np.sin(np.radians(REAL_TABLE_YAW_DEG))
        dx, dy = x - REAL_TABLE_CENTER[0], y - REAL_TABLE_CENTER[1]
        u, v = c * dx + s * dy, -s * dx + c * dy            # table frame
        return max(abs(u), abs(v)) <= REAL_TABLE_SIDE / 2 - margin
    return (_table_x_min + margin <= x <= _table_x_max - margin) and abs(y) <= TABLE_WIDTH / 2 - margin

# Real Franka Hand: hand frame -> fingertip contact point is ~0.1034m along
# local +Z (standard Franka TCP offset). Only used for the tcp_site below.
TCP_OFFSET = 0.1034

# Table: derived from camera_mount.py's TABLE_LENGTH/TABLE_WIDTH/ROBOT_EDGE_X
# so the two files can't disagree about where the table actually is. The
# robot base (at X=ROBOT_EDGE_X, Y=0, Z=0) must sit INSIDE the table
# footprint, not at its lip, so the table extends ROBOT_BASE_MARGIN behind
# the robot's mounting edge as well as forward across TABLE_LENGTH.
ROBOT_BASE_MARGIN = 0.10       # m, table clearance behind the robot base
TABLE_TOP_Z = 0.0
TABLE_THICKNESS = 0.75          # m, how far the table body extends below Z=0

_table_x_min = ROBOT_EDGE_X - ROBOT_BASE_MARGIN
_table_x_max = ROBOT_EDGE_X + TABLE_LENGTH
TABLE_HALF_SIZE = np.array([(_table_x_max - _table_x_min) / 2,
                            TABLE_WIDTH / 2,
                            TABLE_THICKNESS / 2])
TABLE_POS = np.array([(_table_x_max + _table_x_min) / 2, 0.0,
                       TABLE_TOP_Z - TABLE_HALF_SIZE[2]])
FLOOR_Z = TABLE_POS[2] - TABLE_HALF_SIZE[2]  # m, floor level = table's bottom (legs stand here)

# Fixed object: 5cm cube resting on the table surface, centered under the
# camera's look-at point (matches the Milestone-1 pick target).
OBJECT_HALF_SIZE = 0.025
OBJECT_POS = np.array([LOOK_AT[0], LOOK_AT[1], TABLE_TOP_Z + OBJECT_HALF_SIZE])
if REAL:
    OBJECT_POS = np.array([0.39, 0.0, TABLE_TOP_Z + OBJECT_HALF_SIZE])

# ------------------------------------------------------------------ DRAWER TASK (TASK=drawer)
# A closed CABINET with one drawer at a FIXED place on the table, at the side of the work area (+y edge of the table,
# fully on the table), drawer front facing the work area; vertical fin handle. Closed, the drawer front fills the
# cabinet opening: the cube inside cannot be seen. Task: grasp the handle, pull the drawer DRAWER['open'] out, release,
# take the cube out, place it on the yellow tape (random on the table, outside the cabinet / drawer). The open drawer
# still reaches a little under the cabinet top: a cube there needs a tilted gripper, wrist and elbow low (the posture
# part of the task). TASK unset = the pick-and-place scene, unchanged.
# Geometry is given in the CABINET frame: origin = middle of the front face at table height, +x = into the cabinet
# (the drawer opens along -x), +y lateral; the frame sits at DRAWER['origin'] with yaw DRAWER['yaw'] in the world.
TASK = os.environ.get("TASK", "pickplace")
# ------------------------------------------------------------------ BEAM TASK (TASK=beam)
# pick-and-place + a static overhead beam that the gripper never needs to touch but the arm links do
# (claude/obstacle_design_2026-12-11.md): box centre / half sizes in the base frame (= world, table top z = 0).
BEAM = dict(pos=np.array([0.20, 0.0, 0.58]), half=np.array([0.03, 0.60, 0.03]), rgba=[0.55, 0.55, 0.58, 1.0])
if os.environ.get("BEAM_POS"):                       # e.g. BEAM_POS=0.15,0,0.63 (held-out beams later)
    BEAM["pos"] = np.array([float(v) for v in os.environ["BEAM_POS"].split(",")])
DRAWER = dict(
    edge_x=0.0,             # front face (local x)
    board_x1=0.26, board_y=0.20, board_z=0.10, board_t=0.02,     # cabinet: depth, half width, top underside z, top t
    side_t=0.015,           # side / back wall thickness
    bottom_z=0.020,         # top of the drawer bottom plate (the cube rests on it)
    wall_z=0.06,            # top of the drawer walls (the FR3 hand is 20 cm wide: a deep box cannot be reached into)
    in_x=(0.015, 0.235), in_y=0.14,                              # drawer interior, closed (local x range, |local y|)
    handle=(-0.040, 0.0, 0.065),                                 # grasp point: middle of the bar handle (local)
    open=0.20,              # how far the task pulls the drawer out [m]
    travel=0.23,            # slide range
    yaw=np.pi / 2,          # cabinet frame yaw: +x local = +y world (the cabinet stands at the +y side)
)
_cab_back_y = TABLE_POS[1] + TABLE_HALF_SIZE[1] - 0.015          # back of the cabinet 1.5 cm inside the table edge
DRAWER["origin"] = np.array([0.45, _cab_back_y - DRAWER["board_x1"], TABLE_TOP_Z])
_c, _s = np.cos(DRAWER["yaw"]), np.sin(DRAWER["yaw"])
DRAWER["R"] = np.array([[_c, -_s, 0.0], [_s, _c, 0.0], [0.0, 0.0, 1.0]])   # cabinet frame -> world


def drawer_to_world(p_local):
    return DRAWER["origin"] + DRAWER["R"] @ np.asarray(p_local, float)


def drawer_from_world(p):
    return DRAWER["R"].T @ (np.asarray(p, float) - DRAWER["origin"])


if TASK == "drawer":
    OBJECT_POS = drawer_to_world([0.12, 0.0, DRAWER["bottom_z"] + OBJECT_HALF_SIZE])
OBJECT_RGBA = [0.1, 0.8, 0.1, 1.0]
OBJECT_MASS = 0.05

# ============================================================================


def build_spec() -> mujoco.MjSpec:
    fr3 = mujoco.MjSpec.from_file(FR3_XML)
    hand = mujoco.MjSpec.from_file(HAND_XML)
    d435i = mujoco.MjSpec.from_file(D435I_XML)
    for light in d435i.lights:
        light.active = 0  # d435i.xml ships its own preview light -- disable it,
                           # or it becomes a second, uncontrolled light source
                           # once attached (this was causing the double-shadow).

    wb = fr3.worldbody

    # --- attach gripper at the arm's attachment_site (no IK, just a rigid weld) ---
    site = fr3.site("attachment_site")
    fr3.attach(hand, prefix="hand_", site=site)

    # TCP (tool-center-point) site at the fingertip midpoint, used only by
    # solve_fixed_poses.py's one-time offline IK -- never referenced by the
    # actual data-generation loop, which stays pure joint-space playback.
    hand_body = fr3.body("hand_hand")
    hand_body.add_site(name="tcp_site", pos=[0, 0, TCP_OFFSET])

    # --- optional finger-pad contact model, chosen by the environment variable FR3_PAD ---
    #   default : menagerie hand.xml as is (friction 1, soft default contact, no priority)
    #   robotiq : the SAME pad contact as the Robotiq 2F-85 of the UR5e (friction 0.7, solref 0.004,
    #             solimp 0.95/0.99, priority 1) -> both grippers differ only in geometry and force
    #   high    : robotiq stiffness + friction 1.5 and torsional friction 0.02 (condim 4)
    pad = os.environ.get("FR3_PAD", "high" if TASK == "drawer" else "default")   # drawer: tilted grasps need grip
    if pad != "default":
        n_pad = 0
        for bn in ("hand_left_finger", "hand_right_finger"):
            for g in fr3.body(bn).find_all(mujoco.mjtObj.mjOBJ_GEOM):
                if g.type != mujoco.mjtGeom.mjGEOM_BOX:          # the 5 fingertip pad boxes per finger
                    continue
                g.priority = 1
                g.solref = [0.004, 1.0]
                g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
                if pad == "robotiq":
                    g.friction = [0.7, 0.005, 0.0001]
                elif pad == "high":
                    g.friction = [1.5, 0.02, 0.0001]
                    g.condim = 4
                else:
                    raise SystemExit(f"FR3_PAD={pad}: use default / robotiq / high")
                n_pad += 1
        print(f"[build_scene] FR3_PAD={pad}: {n_pad} finger pad geoms changed")

    # --- static D435i visual mesh + camera sensor, both at the computed mount pose ---
    cam_pos = camera_world_pos()
    # Explicit tilt/yaw (not look-at): honors CAM_TILT_DEG exactly as set,
    # rather than deriving whatever angle the table geometry happens to imply.
    cam_quat = fixed_tilt_yaw_quat(CAM_TILT_DEG, CAM_YAW_DEG)
    if not REAL:                 # real lab: no D435i on a mount (the 'd435' camera stays, unused)
        cam_frame = wb.add_frame(pos=cam_pos.tolist(), quat=cam_quat.tolist())
        fr3.attach(d435i, prefix="cam_", frame=cam_frame)
    wb.add_camera(name="d435", pos=cam_pos.tolist(), quat=cam_quat.tolist(),
                   fovy=D435_FOVY_DEG)

    # --- table (static, wood-look, matte finish) ---
    wood_mat = fr3.add_material(
        name="wood_table", rgba=[0.65, 0.50, 0.32, 1.0],
        specular=0.1, shininess=0.1, reflectance=0.02,
    )
    if REAL:
        _add_real_lab(fr3, wb)
    else:
        table = wb.add_body(name="table", pos=TABLE_POS.tolist())
        table.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=TABLE_HALF_SIZE.tolist(), material="wood_table")

    # --- floor: cream/beige ceramic tile (checker pattern, matte) ---
    floor_tex = fr3.add_texture(
        name="floor_tile", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.93, 0.88, 0.78], rgb2=[0.85, 0.79, 0.66],
        mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.6, 0.55, 0.45],
        width=300, height=300,
    )
    floor_mat = fr3.add_material(
        name="floor_tile_mat", textures=["", "floor_tile"],
        texuniform=True, texrepeat=[8, 8], reflectance=0.03,
    )
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                pos=[TABLE_POS[0], 0.0, FLOOR_Z], size=[3.0, 3.0, 0.02],
                material="floor_tile_mat")

    # --- object (free body, the pick target) ---
    obj = wb.add_body(name="object", pos=OBJECT_POS.tolist())
    obj.add_freejoint(name="object_freejoint")
    obj.add_geom(name="object_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[OBJECT_HALF_SIZE] * 3, rgba=OBJECT_RGBA, mass=OBJECT_MASS, condim=4)

    if TASK == "drawer":
        _add_drawer(fr3, wb)
    if TASK == "beam":
        wb.add_geom(name="beam", type=mujoco.mjtGeom.mjGEOM_BOX, pos=BEAM["pos"].tolist(),
                    size=BEAM["half"].tolist(), rgba=BEAM["rgba"])

    # --- lighting (randomized per-episode by domain_rand.py) ---
    # MuJoCo's default headlight is on unless disabled -- combined with the
    # key_light below that's TWO light sources (hence two shadows). Turn it
    # off so only our own controllable light remains.
    fr3.visual.headlight.active = 0
    wb.add_light(name="key_light", pos=[0.5, 0.0, 2.0], dir=[0, 0, -1],
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

    return fr3


def _add_drawer(spec, wb):
    """closed cabinet (top, sides, back) + drawer (slide joint 'drawer_slide', negative = open) with a fin handle;
    closed, the drawer front fills the cabinet opening"""
    D = DRAWER
    wood = spec.add_material(name="desk_mat", rgba=[0.55, 0.42, 0.30, 1.0], specular=0.1, reflectance=0.0)
    light = spec.add_material(name="drawer_mat", rgba=[0.78, 0.76, 0.70, 1.0], specular=0.1, reflectance=0.0)
    x0, x1, y, zt, t, st = D["edge_x"], D["board_x1"], D["board_y"], D["board_z"], D["board_t"], D["side_t"]
    yaw = DRAWER["yaw"]; quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    frame = wb.add_body(name="cabinet_frame", pos=DRAWER["origin"].tolist(), quat=quat)
    cab = frame.add_body(name="desk")
    box = lambda nm, size, pos: cab.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos,
                                             material="desk_mat")
    box("desk_board", [(x1 - x0) / 2, y, t / 2], [(x0 + x1) / 2, 0, zt + t / 2])                    # top
    for sgn, nm in ((1, "desk_side_l"), (-1, "desk_side_r")):
        box(nm, [(x1 - x0) / 2, st / 2, zt / 2], [(x0 + x1) / 2, sgn * (y - st / 2), zt / 2])
    box("desk_back", [st / 2, y - st, zt / 2], [x1 - st / 2, 0, zt / 2])
    ix0, ix1 = D["in_x"]; iy = D["in_y"]; bz, wz = D["bottom_z"], D["wall_z"]
    dr = frame.add_body(name="drawer", pos=[0, 0, 0])
    dr.add_joint(name="drawer_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
                 range=[-D["travel"], 0.0], damping=2.0, frictionloss=0.5, armature=0.02)
    hz = (wz - (bz - 0.01)) / 2                                   # wall half height (from the bottom plate's base)
    zc = (bz - 0.01) + hz
    g = lambda nm, size, pos, mat="drawer_mat": dr.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, size=size,
                                                              pos=pos, material=mat, mass=0.15)
    g("drawer_bottom", [(ix1 - ix0) / 2 + 0.01, iy + 0.01, 0.005], [(ix0 + ix1) / 2, 0, bz - 0.005])
    g("drawer_back", [0.005, iy + 0.01, hz], [ix1 + 0.005, 0, zc])
    g("drawer_left", [(ix1 - ix0) / 2, 0.005, hz], [(ix0 + ix1) / 2, iy + 0.005, zc])
    g("drawer_right", [(ix1 - ix0) / 2, 0.005, hz], [(ix0 + ix1) / 2, -iy - 0.005, zc])
    # front panel: fills the cabinet opening (between the side walls, table to the top, 1.5 mm gaps)
    g("drawer_front", [0.0075, y - st - 0.0015, (zt - 0.0015 - 0.001) / 2], [x0 + 0.0075, 0, 0.001 + (zt - 0.0025) / 2],
      "desk_mat")
    hx, hy, hzz = D["handle"]
    # vertical bar handle (D-pull) on two standoffs, 4 cm in front of the drawer front, grasped from the front with
    # the gripper low and almost horizontal
    hg = dr.add_geom(name="drawer_handle", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.008, 0.007, 0.03],
                     pos=[hx, hy, hzz], material="desk_mat", mass=0.05)        # square bar: flat faces for the pads
    hg.friction = [2.0, 0.02, 0.0001]                              # rubber-coated bar: the pads must not slip on it
    hg.condim, hg.priority = 4, 2
    for dz in (-0.025, 0.025):
        g(f"drawer_handle_post{'lo' if dz < 0 else 'hi'}", [(x0 - hx) / 2, 0.005, 0.005], [(x0 + hx) / 2, hy, hzz + dz],
          "desk_mat")
    dr.add_site(name="handle_site", pos=[hx, hy, hzz], size=[0.005, 0.005, 0.005])
    tape = wb.add_body(name="place_target", mocap=True, pos=[0.45, -0.22, TABLE_TOP_Z + 0.0004])   # yellow tape square
    hs, w = 0.035, 0.010
    for nm, size, pos in (("n", [hs, w / 2, 0.0004], [0, hs - w / 2, 0]), ("s", [hs, w / 2, 0.0004], [0, -hs + w / 2, 0]),
                          ("w", [w / 2, hs, 0.0004], [-hs + w / 2, 0, 0]), ("e", [w / 2, hs, 0.0004], [hs - w / 2, 0, 0])):
        tape.add_geom(name=f"place_target_{nm}", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos,
                      rgba=[0.95, 0.80, 0.10, 1.0], contype=0, conaffinity=0)
    ex = spec.add_exclude()                                        # the slide guides the drawer: no cabinet contacts
    ex.bodyname1, ex.bodyname2 = "desk", "drawer"


def _look_at_quat(pos, target):
    """MuJoCo camera: looks along its -z axis, +y is image-up, no roll."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = pos - target; z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    return q


def _add_real_lab(spec, wb):
    """Diamond table, robot stand, the two webcams (camera + housing + pole)."""
    half = REAL_TABLE_SIDE / 2
    yaw = np.radians(REAL_TABLE_YAW_DEG)
    table = wb.add_body(name="table", pos=[REAL_TABLE_CENTER[0], REAL_TABLE_CENTER[1], TABLE_POS[2]],
                        quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    # the lab table is a dark charcoal board (matte); gen_vision_data's table randomization starts from this colour
    dark = spec.add_material(name="lab_table", rgba=[0.16, 0.17, 0.19, 1.0], specular=0.15, shininess=0.1,
                             reflectance=0.0)
    table.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, TABLE_HALF_SIZE[2]],
                   material="lab_table")
    grey = spec.add_material(name="stand_mat", rgba=[0.35, 0.36, 0.38, 1.0], specular=0.2, reflectance=0.0)
    white = spec.add_material(name="plate_mat", rgba=[0.88, 0.88, 0.86, 1.0], specular=0.2, reflectance=0.0)
    # the UR5e sits ON the table at its near corner (since 2026-12-13 the webcams stand beyond the far edges), on a
    # 20 x 20 cm white plate aligned with the table edges, ending at them; visual only (base and table top are level within 1 mm)
    wb.add_geom(name="robot_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[REAL_BASE_EDGE, REAL_BASE_EDGE, 0.0005],
                pos=[0.0, 0.0, TABLE_TOP_Z + 0.0005], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
                material="plate_mat", contype=0, conaffinity=0)
    black = spec.add_material(name="webcam_mat", rgba=[0.06, 0.06, 0.07, 1.0], specular=0.3)
    for name, (pos, look, fovy, *quat) in REAL_CAMS.items():
        q = np.asarray(quat[0], float) / np.linalg.norm(quat[0]) if quat else _look_at_quat(pos, look)
        wb.add_camera(name=name, pos=list(pos), quat=list(q), fovy=fovy)
        # housing a little BEHIND the lens (camera -z = view direction), named rig_<camera>: hidden in the
        # camera's own image by gen_vision_data (each camera sees the OTHER one, as in the lab)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
        rig = wb.add_body(name=f"rig_{name}", pos=(np.asarray(pos) + 0.035 * R[:, 2]).tolist(), quat=list(q))
        rig.add_geom(name=f"rig_{name}_housing", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.022, 0.025],
                     material="webcam_mat", contype=0, conaffinity=0)
        top = np.asarray(pos) + 0.035 * R[:, 2] - [0, 0, 0.03]
        pole = wb.add_body(name=f"rig_{name}_pole", pos=[top[0], top[1], (top[2] + FLOOR_Z) / 2])
        pole.add_geom(name=f"rig_{name}_pole_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      size=[0.012, (top[2] - FLOOR_Z) / 2, 0], material="stand_mat", contype=0, conaffinity=0)


def build_model() -> mujoco.MjModel:
    return build_spec().compile()


if __name__ == "__main__":
    spec = build_spec()
    model = spec.compile()

    OUT_XML_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_XML_PATH.write_text(spec.to_xml())
    print(f"Wrote assembled scene to {OUT_XML_PATH}")

    print(f"nq={model.nq} nu={model.nu} nbody={model.nbody} ncam={model.ncam}")
    print("\nJoints:")
    for i in range(model.njnt):
        print(" ", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i))
    print("\nActuators:")
    for i in range(model.nu):
        print(" ", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i))
    print("\nCameras:")
    for i in range(model.ncam):
        print(" ", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i))

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        print("\nfr3.xml 'home' keyframe qpos (padded with 0s for the added "
              "gripper DOFs):", model.key_qpos[key_id])