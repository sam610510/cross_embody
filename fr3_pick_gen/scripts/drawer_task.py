"""DRAWER task (TASK=drawer, build_scene.DRAWER): a STATE-BASED (Markovian) FR3 expert, as decision_core/state_expert.py.

Task: the drawer of a desk starts closed with the cube inside (random position AND yaw); the arm grasps the fin
handle, pulls the drawer DRAWER['open'] out, releases it, takes the cube out and places it on the tape (random on the
table), aligned with the tape (yaw mod 90 deg). Part of the open drawer is still under the desk board.

The GRASP is not fixed: GraspPlanner searches the gripper orientations that can hold a cube -- yaw on a pair of cube
faces (cube yaw + k*90 deg) and any tilt about the finger axis (pads stay parallel to the faces), i.e. the approach
axis may lean in ANY of the four face directions -- and takes the most upright one whose approach and grasp poses
are reachable and collision-free (FR3 vs desk / drawer). The choice depends on the cube / drawer pose only (cached),
so the expert stays Markovian.

Rules (true sim state; the policy never sees them), first match wins:
  gripper closed on the handle      -> PULL along -x until the drawer is open, then OPEN the gripper
  cube held                          -> LIFT along the grasp axis, OUT from under the board (-x), UP over the walls
                                        (turning upright), TRANSFER / LOWER the cube onto the tape while turning the
                                        wrist so the cube ends aligned with it, OPEN
  gripper closed on nothing          -> OPEN;  closed on the cube, fingers moving -> wait
  gripper open, cube on the tape     -> RETREAT up (done)
  gripper open, drawer not open      -> HANDLE: onto the fin from the front, close
  gripper open, just let go the fin  -> LEAVE: up
  gripper open, drawer open          -> GRASP: down a funnel along the planned grasp axis, close
Motion: straight line towards the rule's target (speed min(v_max, sqrt(2 a d))), orientation turned towards the
target at <= rot_speed; joints from damped-least-squares IK with a null-space pull to a reference posture.
"""
import numpy as np
import mujoco

PH = ["handle", "pull", "release", "leave", "approach", "descend", "close", "lift", "out", "transfer", "lower",
      "open", "retreat"]
P = {n: i for i, n in enumerate(PH)}
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
LOW_Q = np.array([0.0, 0.35, 0.0, -2.35, 0.0, 2.65, 0.7853])        # elbow low, forearm flat: reaching under a board


def R_down(yaw):
    """gripper pointing down; at yaw 0 the fingers close along world y"""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])


def rot_axis(u, ang):
    u = np.asarray(u, float) / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def grasp_R(yaw, tilt):
    """face-aligned grasp: down at `yaw`, then tilted by `tilt` about the finger axis (pads stay on the faces)"""
    R0 = R_down(yaw)
    return rot_axis(R0[:, 1], tilt) @ R0


def wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def yaw_of(Rm):
    return float(np.arctan2(Rm[1, 0], Rm[0, 0]))


def rot_err(R_t, R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, (R_t @ R.T).flatten())
    v = q[1:]; n = np.linalg.norm(v)
    if n < 1e-9:
        return np.zeros(3)
    ang = 2 * np.arctan2(n, q[0])
    if ang > np.pi:
        ang -= 2 * np.pi
    return v / n * ang


def ik(m, d, site, qadr, vadr, p_t, R_t, q0, lo, hi, ref, iters=200, ns=0.05):
    """damped least squares on the tcp site, null-space pull to the reference posture `ref`
    -> q, position error [m], orientation error [rad]"""
    q = q0.copy()
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[qadr] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        e = np.concatenate([p_t - d.site_xpos[site], rot_err(R_t, d.site_xmat[site].reshape(3, 3))])
        if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3:
            break
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, vadr], jr[:, vadr]])
        JJt = J @ J.T + 1e-4 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, e)
        N = np.eye(len(q)) - J.T @ np.linalg.solve(JJt, J)
        dq += N @ (ns * (ref - q))
        q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
    d.qpos[qadr] = q; mujoco.mj_kinematics(m, d)
    e = np.concatenate([p_t - d.site_xpos[site], rot_err(R_t, d.site_xmat[site].reshape(3, 3))])
    return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))


def _quat(Rm):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(Rm, float).reshape(9)); return q


def _mat(q):
    Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q); return Rm.reshape(3, 3)


def turn(R0, R1, max_ang):
    q0, q1 = _quat(R0), _quat(R1)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    c = float(np.clip(np.dot(q0, q1), -1.0, 1.0)); ang = 2 * np.arccos(c)
    if ang <= max_ang or ang < 1e-9:
        return _mat(q1)
    s = max_ang / ang; th = np.arccos(c)
    q = (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)
    return _mat(q / np.linalg.norm(q))


class GraspPlanner:
    """the most upright collision-free, reachable face-aligned grasp of the cube where it lies (cached per pose)"""

    def __init__(self, m, site, qadr, vadr, lo, hi, robot_b, obst_b, finger_qadr, tilts_deg=range(0, 75, 10),
                 hover=0.10, shifts=()):
        self.m, self.site, self.qadr, self.vadr, self.lo, self.hi = m, site, qadr, vadr, lo, hi
        self.robot_b, self.obst_b, self.fq = robot_b, obst_b, finger_qadr
        self.tilts = [np.radians(t) for t in tilts_deg]
        self.hover = hover
        # safety margin: the grasp must also be collision-free with the gripper SHIFTED by each of these vectors
        # (e.g. 1 cm towards the cabinet: the drawer stops a few mm short, the cube slides, the arm tracks with mm error)
        self.shifts = [np.asarray(v, float) for v in shifts]
        self.d = mujoco.MjData(m)
        self.cache = {}
        self.last_q = None                                       # the IK posture of the chosen grasp

    def _clear(self, d):
        mujoco.mj_forward(self.m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if c.dist < 0.0 and ((b1 in self.robot_b and b2 in self.obst_b) or (b2 in self.robot_b and b1 in self.obst_b)):
                return False
        return True

    def plan(self, qpos_world, cube, cube_R):
        """-> list of the feasible grasps at the smallest feasible tilt, each (R_grasp, unit axis from the TCP towards
        the wrist, tilt rad, grasp posture q); None if there is none. The expert takes the one nearest to the current
        gripper orientation (turning the other way round can run joint 7 into its limit)"""
        key = tuple(np.round(cube, 3)) + (round(yaw_of(cube_R) % (np.pi / 2), 2),)
        if key in self.cache:
            return self.cache[key]
        d = self.d
        cy = yaw_of(cube_R)
        best = None
        for th in self.tilts:
            for sg in ((1,) if th == 0 else (1, -1)):
                for k in range(4):
                    R = grasp_R(cy + k * np.pi / 2, sg * th)
                    a = -R[:, 2]
                    ok, q = True, None
                    seed = HOME_Q + min(th / np.radians(55), 1.0) * (LOW_Q - HOME_Q)
                    for s in (self.hover, 0.05, 0.0, -0.004):   # approach -> grasp (+4 mm reserve), warm-started
                        for sh in [np.zeros(3)] + (self.shifts if s < self.hover else []):
                            d.qpos[:] = qpos_world
                            d.qpos[self.fq] = 0.04               # fingers open
                            q1, ep, er = ik(self.m, d, self.site, self.qadr, self.vadr, cube + s * a + sh, R,
                                            seed if q is None else q, self.lo, self.hi, seed, iters=150)
                            if ep > 0.002 or er > 0.02 or not self._clear(d):
                                ok = False
                                break
                            if not sh.any():
                                q_main = q1
                        if not ok:
                            break
                        q = q_main
                    if ok:
                        best = (best or []) + [(R, a, sg * th, q)]
            if best:
                break
        self.cache[key] = best
        return best


class DrawerExpert:
    def __init__(self, D, half, hz, planner, speed=0.15, acc=0.5, vmin=0.01, pull_speed=0.05, rot_speed=90.0,
                 funnel=3.0, succ=0.010, tape_yaw=0.0):
        self.D, self.half, self.hz, self.gp = D, half, hz, planner
        self.speed, self.acc, self.vmin, self.pull = speed, acc, vmin, pull_speed
        self.max_rot = np.radians(rot_speed) / hz
        self.funnel, self.succ, self.tape_yaw = funnel, succ, tape_yaw
        self.GRASP_Z = D["bottom_z"] + half                  # TCP at the cube centre (in the drawer)
        self.PLACE_Z = half + 0.005
        self.HOVER, self.SAFE_Z = 0.10, D["wall_z"] + half + 0.07
        self.grasp = None                                    # the planned grasp of the current approach
        self.o, self.Rc = np.asarray(D["origin"], float), np.asarray(D["R"], float)   # cabinet frame in the world
        # gripper on the fin: upright, fingers closing along the cabinet's y (the fin sticks out 9.5 cm: the 20 cm wide
        # hand, parallel to the cabinet front, then stays clear of the cabinet top's edge)
        # the bar handle: approach into the cabinet, 20 deg downward (wrist a little higher), fingers closing along the
        # cabinet's y on the vertical bar; the hand stays low, just above the table
        pitch = np.radians(20.0)
        zt = self.W([np.cos(pitch), 0.0, 0.0]) + np.array([0, 0, -np.sin(pitch)])
        yt = self.W([0.0, 1.0, 0.0])
        self.Rh0 = np.column_stack([np.cross(yt, zt), yt, zt])
        self.Rh1 = np.column_stack([np.cross(-yt, zt), -yt, zt])       # the same grasp rolled 180 deg

    def Rh_for(self, R):
        """the fin grasp orientation nearer to the current one: yaw or yaw + 180 deg (the gripper is symmetric; turning
        the other way round would run joint 7 into its limit)"""
        return min((self.Rh0, self.Rh1), key=lambda Rm: float(np.linalg.norm(rot_err(Rm, R))))

    def L(self, p):
        """world point -> cabinet frame"""
        return self.Rc.T @ (np.asarray(p, float) - self.o)

    def W(self, v):
        """cabinet-frame DIRECTION -> world"""
        return self.Rc @ np.asarray(v, float)

    def move(self, p, tgt, vmax=None):
        d = tgt - p; n = float(np.linalg.norm(d))
        if n < 1e-6:
            return p.copy()
        v = float(np.clip(np.sqrt(2 * self.acc * n), self.vmin, vmax or self.speed))
        return p + d / n * min(n, v / self.hz)

    def rule(self, s):
        """the task rule (_rule) + the desk as an obstacle: a TCP above the board (or right next to its edge, higher
        than the board) first moves back in front of it, at its own height, before anything else"""
        r = self._rule(s)
        if r is None:
            return None
        tgt, Rt, g, wait, ph, done, vmax = r
        D, p = self.D, s["p"]
        pl, tl = self.L(p), self.L(tgt)
        over = pl[0] > D["edge_x"] - 0.04 and abs(pl[1]) < D["board_y"] + 0.05 and p[2] > D["board_z"] + D["board_t"] - 0.005
        if over and not wait and tl[0] > D["edge_x"] - 0.12 - 1e-6:          # above the cabinet: out in front of it
            tgt = self.o + self.Rc @ np.array([D["edge_x"] - 0.10, pl[1], max(p[2], D["board_z"] + D["board_t"] + 0.12)])
        return tgt, Rt, g, wait, ph, done, vmax

    def _rule(self, s):
        """s: dict(p, R, closed, settled, opened, cube, cube_R, place, handle, open, qpos) -> (tgt, R_t, closed, wait,
        phase, done, vmax) or None (no valid label)"""
        D, half = self.D, self.half
        p, R, closed, cube, place, H = s["p"], s["R"], s["closed"], s["cube"], s["place"], s["handle"]
        H = H + 0.012 * self.Rh0[:, 2]          # grasp the bar 1.2 cm deep between the pads, not with the fingertips
        Rc, opn = s["cube_R"], s["open"]
        if Rc[2, 2] < 0.95 and not closed:
            return None                                                   # tipped (held in a tilted gripper is fine)
        drawer_open = opn >= D["open"] - 0.015                           # (hysteresis: a bump may push it back a bit)
        at_handle = np.linalg.norm(p - H) < 0.02
        near_place = np.linalg.norm(cube[:2] - place[:2]) < self.succ
        held = closed and np.linalg.norm(cube - p) < 0.05 and (cube[2] > self.GRASP_Z + 0.004 or near_place
                                                                or s.get("lifting", False))
        if closed and at_handle and not held:
            if not s["settled"]:
                return p, R, True, True, P["handle"], False, None         # fingers still closing on the fin
            if opn < D["open"] - 0.003:                                  # pull all the way
                tgt = p + self.W([-(D["open"] + 0.002 - opn), 0.0, 0.0])
                v = min(self.pull, 0.02 + 0.5 * max(opn, 0.0))           # gentle start: the pads must not slip
                return tgt, self.Rh_for(R), True, False, P["pull"], False, v
            return p, R, False, True, P["release"], False, None
        if held:
            off = cube - p
            if cube[2] < self.GRASP_Z + 0.012 and not near_place:          # first lift it off the drawer bottom
                return p - 0.02 * R[:, 2], R, True, False, P["lift"], False, 0.05
            cl, pl, offl = self.L(cube), self.L(p), self.Rc.T @ off
            under = cl[0] + half > D["edge_x"] - 0.01 and cube[2] < D["wall_z"] + half + 0.02
            if under:                                                     # out from under the cabinet top, forward
                tgt = self.o + self.Rc @ np.array([D["edge_x"] - half - 0.03 - offl[0], pl[1], p[2] + 0.01])
                return tgt, R, True, False, P["out"], False, 0.08
            # upright again, wrist turned so that the cube ends aligned with the tape (yaw mod 90)
            fy = float(np.arctan2(R[0, 1], -R[1, 1]))                     # yaw of the finger axis (= R_down's yaw)
            Rd = R_down(fy - wrap90(yaw_of(Rc) - self.tape_yaw))
            if cube[2] < self.SAFE_Z - 0.005 and np.linalg.norm(cube[:2] - place[:2]) > 0.03:
                return np.r_[p[:2], self.SAFE_Z - off[2] + 0.01], Rd, True, False, P["lift"], False, None
            tgt = place[:2] - off[:2]
            e = float(np.linalg.norm(tgt - p[:2]))
            yaw_e = abs(np.degrees(wrap90(yaw_of(Rc) - self.tape_yaw)))
            if e < 0.002 and yaw_e < 3.0 and (p[2] - self.PLACE_Z < 0.003 or cube[2] < half + 0.004):
                return p, R, False, True, P["open"], False, None
            z = self.PLACE_Z + min(self.funnel * e + 0.002 * yaw_e, self.HOVER)
            return np.r_[tgt, z], Rd, True, False, (P["transfer"] if e > 0.02 else P["lower"]), False, None
        if closed:                                                        # closed, not on the handle, not holding
            if np.linalg.norm(cube - p) >= 0.02:
                return p, R, False, True, P["open"], False, None          # missed: open where it is
            if not s["settled"]:
                return p, R, True, True, P["close"], False, None
            return p - 0.02 * R[:, 2], R, True, False, P["lift"], False, 0.05
        # ---------------- gripper open
        resting = abs(cube[2] - half) < 0.004
        if resting and near_place:
            if not s["opened"]:
                return p, R, False, True, P["open"], False, None
            zr = self.PLACE_Z + 0.12
            return np.r_[p[:2], zr], R, False, False, P["retreat"], p[2] > zr - 0.005, None
        if not drawer_open:
            a = -self.Rh0[:, 2]                                          # onto the bar from the front, low
            r = p - H; along = float(r @ a); perp = float(np.linalg.norm(r - along * a))
            if perp < 0.002 and abs(along) < 0.003:
                return p, R, True, True, P["handle"], False, None
            return H + min(self.funnel * perp, 0.10) * a, self.Rh_for(R), False, False, P["handle"], False, None
        if np.linalg.norm(p - H) < 0.06 and p[2] < H[2] + 0.03:             # just let go of the bar: back off, up
            if not s["opened"]:
                return p, R, False, True, P["release"], False, None
            return H - 0.08 * self.Rh0[:, 2] + [0, 0, 0.04], R, False, False, P["leave"], False, None
        g = self.gp.plan(s["qpos"], cube, Rc)
        if g is None:
            return None                                                   # no collision-free grasp
        g = min(g, key=lambda c: float(np.linalg.norm(rot_err(c[0], R))))     # nearest to the current orientation
        Rt, a = g[0], g[1]
        self.grasp = g
        r = p - cube
        along = float(r @ a); perp = float(np.linalg.norm(r - along * a))
        ang = np.degrees(np.linalg.norm(rot_err(Rt, R)))
        if perp < 0.002 and abs(along) < 0.003 and ang < 3.0:
            return p, R, True, True, P["close"], False, None
        h = min(self.funnel * perp + 0.002 * ang, self.HOVER)
        if perp > 0.03 and p[2] < cube[2] + 0.07:                        # far and low (e.g. just let go of the handle):
            return np.r_[p[:2], cube[2] + self.HOVER], Rt, False, False, P["approach"], False, None   # up first
        return cube + h * a, Rt, False, False, (P["approach"] if perp > 0.02 else P["descend"]), False, None