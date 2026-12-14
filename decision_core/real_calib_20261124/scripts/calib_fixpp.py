# 主點固定在中心、fx=fy，只估計 f 和 k1,k2   用法: python3 calib_fixpp.py A
import cv2, numpy as np, sys, os, glob
PATTERN, SQUARE = (9, 6), 0.027
name = sys.argv[1]
D_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calib")
objp = np.zeros((PATTERN[0]*PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
obj, img = [], []
for f in sorted(glob.glob(os.path.join(D_DIR, f"cam{name}_[0-9]*.png"))):
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCorners(g, PATTERN, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok: obj.append(objp); img.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit))
W, H = g.shape[::-1]
K0 = np.array([[1000., 0, W/2], [0, 1000., H/2], [0, 0, 1]])
flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
         | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
rms, K, D, _, _ = cv2.calibrateCamera(obj, img, (W, H), K0, None, flags=flags)
f = K[0, 0]
print(f"[{name}] {len(obj)} 張  RMS={rms:.3f}  f={f:.1f}  "
      f"HFOV={np.degrees(2*np.arctan(W/2/f)):.1f}°  fovy={np.degrees(2*np.arctan(H/2/f)):.2f}°  k1,k2={np.round(D.ravel()[:2], 4)}")
np.savez(os.path.join(D_DIR, f"cam{name}_intrinsics_{W}x{H}.npz"), K=K, D=D, size=(W, H), focus=165, rms=rms)
