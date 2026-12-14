# 內參標定  用法: python3 calib.py A   或   python3 calib.py B
import cv2, numpy as np, sys, os

CAMS = {
    "A": "/dev/v4l/by-path/pci-0000:0c:00.3-usb-0:2.2:1.0-video-index0",  # video6
    "B": "/dev/v4l/by-path/pci-0000:0c:00.3-usb-0:2.3:1.0-video-index0",  # video8
}
PATTERN = (9, 6)   # 棋盤「內角點」數 (寬, 高)
SQUARE = 0.027     # 格子邊長 (m)，改成實際量到的
W, H = 1280, 720
FOCUS = 165

name = sys.argv[1] if len(sys.argv) > 1 else "A"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calib")
os.makedirs(OUT_DIR, exist_ok=True)

objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE

cap = cv2.VideoCapture(CAMS[name], cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
cap.set(cv2.CAP_PROP_FPS, 30)
ok, f = cap.read()
assert ok and f.shape[:2] == (H, W), f"相機讀取失敗或解析度不對: {f.shape if ok else None}"

obj_pts, img_pts = [], []
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
while True:
    ok, f = cap.read()
    if not ok:
        break
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    found, c = cv2.findChessboardCorners(g, PATTERN, flags=cv2.CALIB_CB_FAST_CHECK)
    v = f.copy()
    if found:
        cv2.drawChessboardCorners(v, PATTERN, c, found)
    cv2.putText(v, f"[{name}] saved {len(obj_pts)}  s=save q=quit",
                (10, 30), 0, 0.8, (0, 255, 0), 2)
    cv2.imshow("calib", v)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('s') and found:
        img_pts.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit))
        obj_pts.append(objp)
        cv2.imwrite(os.path.join(OUT_DIR, f"cam{name}_{len(obj_pts):02d}.png"), f)
    elif k == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

if len(obj_pts) < 10:
    sys.exit(f"只存了 {len(obj_pts)} 張，至少要 10 張")

rms, K, D, _, _ = cv2.calibrateCamera(obj_pts, img_pts, (W, H), None, None)
print(f"RMS = {rms:.3f} px   (<0.5 好；>1 重拍)")
print("K =\n", K)
print("dist =", D.ravel())
out = os.path.join(OUT_DIR, f"cam{name}_intrinsics_{W}x{H}.npz")
np.savez(out, K=K, D=D, size=(W, H), focus=FOCUS, rms=rms)
print("saved ->", out)
