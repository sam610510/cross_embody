# 兩台相機的外參一次完成
#   python3 extrinsic_all.py          拍棋盤 → 碰紅點、藍點 → 算位姿
#   python3 extrinsic_all.py verify   把 TCP 即時投影到畫面上驗證
import cv2, numpy as np, sys, os
import rtde_receive
from rotutil import mat2quat
CAMS = {
    "A": "/dev/v4l/by-path/pci-0000:0c:00.3-usb-0:2.2:1.0-video-index0",
    "B": "/dev/v4l/by-path/pci-0000:0c:00.3-usb-0:2.3:1.0-video-index0",
}
ROBOT_IP = "192.168.1.30"
PATTERN, SQUARE, W, H = (9, 6), 0.027, 1280, 720
D_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calib")
i_end = PATTERN[0] - 1
objp = np.zeros((PATTERN[0]*PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

def load_K(n):
    c = np.load(os.path.join(D_DIR, f"cam{n}_intrinsics_{W}x{H}.npz")); return c["K"], c["D"]
def open_cam(n):
    cap = cv2.VideoCapture(CAMS[n], cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H); return cap
def pt(a): return tuple(int(v) for v in a)
def show(frames):
    cv2.imshow("A | B", cv2.resize(np.hstack(frames), (1280, 360)))

rtde = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
def tcp(): return np.array(rtde.getActualTCPPose()[:3])
caps = {n: open_cam(n) for n in CAMS}
Ks = {n: load_K(n) for n in CAMS}

# ---------- 驗證模式 ----------
if len(sys.argv) > 1 and sys.argv[1] == "verify":
    T = {n: np.load(os.path.join(D_DIR, f"cam{n}_extrinsic.npz"))["T_base_cam"] for n in CAMS}
    print("移動手臂，綠點應該跟著指尖。q 離開")
    while True:
        p = np.append(tcp(), 1.0); frames = []
        for n in CAMS:
            ok, f = caps[n].read()
            pc = (np.linalg.inv(T[n]) @ p)[:3]
            uv, _ = cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), *Ks[n])
            cv2.circle(f, pt(uv.ravel()), 10, (0, 255, 0), 3)
            cv2.putText(f, f"cam{n}  TCP={np.round(p[:3]*1000)}", (10, 40), 0, 1, (0, 255, 0), 2)
            frames.append(f)
        show(frames)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    sys.exit()

# ---------- 1. 拍棋盤 ----------
print("手臂移開，不要擋到棋盤。兩台都偵測到後按 c，q 離開")
got = None
while True:
    frames, det = [], {}
    for n in CAMS:
        ok, f = caps[n].read()
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        found, c = cv2.findChessboardCorners(g, PATTERN)
        v = f.copy()
        if found:
            c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit).reshape(-1, 2)
            det[n] = c
            cv2.drawChessboardCorners(v, PATTERN, c.reshape(-1, 1, 2), True)
            cv2.circle(v, pt(c[0]), 14, (0, 0, 255), 4)
            cv2.circle(v, pt(c[i_end]), 14, (255, 0, 0), 4)
        cv2.putText(v, f"cam{n} {'OK' if found else '---'}", (10, 40), 0, 1.2, (0, 255, 0), 3)
        frames.append(v)
    show(frames)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('c') and len(det) == 2:
        got = det
        cv2.imwrite(os.path.join(D_DIR, "extrinsic_AB.png"), np.hstack(frames)); break
    if k == ord('q'): break
cv2.destroyAllWindows()
if got is None: sys.exit("沒有擷取到")

pnp = {}
for n in CAMS:
    ok, rv, tv = cv2.solvePnP(objp, got[n].reshape(-1, 1, 2).astype(np.float32), *Ks[n])
    p, _ = cv2.projectPoints(objp, rv, tv, *Ks[n])
    err = np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - got[n])**2, axis=1)))
    pnp[n] = (cv2.Rodrigues(rv)[0], tv.ravel())
    print(f"cam{n}: PnP 誤差 {err:.3f} px, 距離 {np.linalg.norm(tv):.3f} m")
print("請確認兩台畫面的紅點是同一個物理角點（圖存在 calib/extrinsic_AB.png）")

# ---------- 2. 碰點 ----------
def read(label):
    input(f"\n{label}: 指尖對準後按 Enter")
    p = tcp(); print(f"  讀到 {np.round(p*1000, 1)} mm"); return p
P0 = read("紅點"); P1 = read("藍點")
dist = np.linalg.norm(P1 - P0) * 1000
print(f"兩點距離 = {dist:.1f} mm (理論 {i_end*SQUARE*1000:.1f})" + ("" if abs(dist - i_end*SQUARE*1000) < 3 else "  ⚠️ 差超過 3 mm，建議重碰"))

# ---------- 3. 計算 ----------
x = P1 - P0; x[2] = 0; x /= np.linalg.norm(x)
for n in CAMS:
    R_cb, t_cb = pnp[n]
    z = np.array([0, 0, 1.0]) if (R_cb[:, 2] @ t_cb < 0) else np.array([0, 0, -1.0])
    y = np.cross(z, x)
    T_bb = np.eye(4); T_bb[:3, :3] = np.column_stack([x, y, z]); T_bb[:3, 3] = P0
    T_cb = np.eye(4); T_cb[:3, :3] = R_cb; T_cb[:3, 3] = t_cb
    T = T_bb @ np.linalg.inv(T_cb)
    pos = T[:3, 3]; q = mat2quat(T[:3, :3] @ np.diag([1, -1, -1]))
    fovy = np.degrees(2*np.arctan(H/2/Ks[n][0][1, 1]))
    print(f"\ncam{n} 位置 (m, UR base): {np.round(pos, 4)}  視線: {np.round(T[:3, 2], 3)}")
    print(f'<camera name="cam{n}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
          f'quat="{q[3]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}" fovy="{fovy:.2f}"/>')
    np.savez(os.path.join(D_DIR, f"cam{n}_extrinsic.npz"), T_base_cam=T, P0=P0, P1=P1)
print("\n完成。執行 python3 extrinsic_all.py verify 驗證")
