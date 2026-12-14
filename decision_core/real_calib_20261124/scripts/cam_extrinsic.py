# 相機相對 UR5e base 的位姿
#   步驟1 (不需手臂): python3 cam_extrinsic.py A capture
#   步驟2 (需手臂):   python3 cam_extrinsic.py A solve
import cv2, numpy as np, sys, os
from rotutil import mat2quat
CAMS = {
    "A": "/dev/v4l/by-path/pci-0000:0c:00.3-usb-0:2.2:1.0-video-index0",
    "B": "/dev/v4l/by-path/pci-0000:0c:00.3-usb-0:2.3:1.0-video-index0",
}
PATTERN, SQUARE, W, H = (9, 6), 0.027, 1280, 720
name, mode = sys.argv[1], sys.argv[2]
D_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calib")
cal = np.load(os.path.join(D_DIR, f"cam{name}_intrinsics_{W}x{H}.npz"))
K, D = cal["K"], cal["D"]
PNP = os.path.join(D_DIR, f"cam{name}_pnp.npz")
objp = np.zeros((PATTERN[0]*PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
i_end = PATTERN[0] - 1

if mode == "capture":
    cap = cv2.VideoCapture(CAMS[name], cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    corners = None
    print("偵測到棋盤後按 c 擷取，q 離開")
    while True:
        ok, f = cap.read()
        if not ok: break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        found, c = cv2.findChessboardCorners(g, PATTERN)
        v = f.copy()
        if found:
            cv2.drawChessboardCorners(v, PATTERN, c, found)
            cv2.circle(v, tuple(int(v_) for v_ in c.reshape(-1, 2)[0]), 12, (0, 0, 255), 3)      # 紅 = 原點
            cv2.circle(v, tuple(int(v_) for v_ in c.reshape(-1, 2)[i_end]), 12, (255, 0, 0), 3)  # 藍
        cv2.imshow("extrinsic", v)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('c') and found:
            corners = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit)
            cv2.imwrite(os.path.join(D_DIR, f"cam{name}_extrinsic.png"), v); break
        if k == ord('q'): break
    cap.release(); cv2.destroyAllWindows()
    if corners is None: sys.exit("沒有擷取到棋盤")
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, D)
    p, _ = cv2.projectPoints(objp, rvec, tvec, K, D)
    err = np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - corners.reshape(-1, 2))**2, axis=1)))
    np.savez(PNP, rvec=rvec, tvec=tvec, corners=corners)
    print(f"PnP 重投影誤差 = {err:.3f} px，相機到棋盤原點距離 = {np.linalg.norm(tvec):.3f} m")
    print(f"已存 {PNP}，畫面存在 cam{name}_extrinsic.png（看紅/藍點在哪個角）")
    sys.exit()

# ---- solve ----
d = np.load(PNP)
R_cb = cv2.Rodrigues(d["rvec"])[0]; t_cb = d["tvec"].ravel()
def ask(label):
    s = input(f"{label} 在 base frame 的 X Y Z (mm, 空白分隔): ")
    return np.array([float(x) for x in s.split()]) / 1000.0
P0 = ask("紅點(原點)"); P1 = ask("藍點")
print(f"兩點距離 = {np.linalg.norm(P1 - P0)*1000:.1f} mm (理論 {i_end*SQUARE*1000:.1f} mm)")
x = P1 - P0; x[2] = 0; x /= np.linalg.norm(x)
z = np.array([0, 0, 1.0]) if (R_cb[:, 2] @ t_cb < 0) else np.array([0, 0, -1.0])
y = np.cross(z, x)
T_base_board = np.eye(4); T_base_board[:3, :3] = np.column_stack([x, y, z]); T_base_board[:3, 3] = P0
T_cam_board = np.eye(4); T_cam_board[:3, :3] = R_cb; T_cam_board[:3, 3] = t_cb
T_base_cam = T_base_board @ np.linalg.inv(T_cam_board)
R_cv = T_base_cam[:3, :3]; pos = T_base_cam[:3, 3]
q = mat2quat(R_cv @ np.diag([1, -1, -1]))
print(f"\n相機 {name} 位置 (m, base frame): {np.round(pos, 4)}")
print("視線方向 (base):", np.round(R_cv[:, 2], 3))
print(f'MuJoCo: <camera name="cam{name}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
      f'quat="{q[3]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}" fovy="{np.degrees(2*np.arctan(H/2/K[1,1])):.2f}"/>')
np.savez(os.path.join(D_DIR, f"cam{name}_extrinsic.npz"), T_base_cam=T_base_cam, P0=P0, P1=P1)
