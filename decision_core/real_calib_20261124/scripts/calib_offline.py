# 從已存的圖片計算內參  用法: python3 calib_offline.py A
import cv2, numpy as np, sys, os, glob
PATTERN, SQUARE = (9, 6), 0.027
name = sys.argv[1] if len(sys.argv) > 1 else "A"
D_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calib")
files = sorted(glob.glob(os.path.join(D_DIR, f"cam{name}_[0-9]*.png")))

objp = np.zeros((PATTERN[0]*PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

def detect(g):
    ok, c = cv2.findChessboardCorners(
        g, PATTERN, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok: return cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit)
    ok, c = cv2.findChessboardCornersSB(g, PATTERN)
    return c if ok else None

obj, img, used = [], [], []
for f in files:
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    c = detect(g)
    if c is not None: obj.append(objp); img.append(c.reshape(-1, 1, 2).astype(np.float32)); used.append(os.path.basename(f))
    else: print("偵測失敗:", os.path.basename(f))
size = g.shape[::-1]
print(f"可用 {len(used)}/{len(files)} 張, size={size}")
if len(used) < 10: sys.exit("可用圖片少於 10 張")

def calib(obj, img, extra=0):
    flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3 | extra
    K0 = np.array([[900., 0, size[0]/2], [0, 900., size[1]/2], [0, 0, 1]])
    if extra: flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    r = cv2.calibrateCamera(obj, img, size, K0.copy(), None, flags=flags)
    return r[0], r[1], r[2]

def per_view(K, D):
    errs = []
    for o, i in zip(obj, img):
        _, rv, tv = cv2.solvePnP(o, i, K, D)
        p, _ = cv2.projectPoints(o, rv, tv, K, D)
        errs.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i.reshape(-1, 2))**2, axis=1)))))
    return errs

def report(tag, rms, K, D):
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    print(f"[{tag}] RMS={rms:.3f}  fx={fx:.1f} fy={fy:.1f} (比 {fx/fy:.3f})  cx={cx:.1f} cy={cy:.1f}  "
          f"HFOV={np.degrees(2*np.arctan(size[0]/(2*fx))):.1f}°  dist={np.round(D.ravel()[:2], 4)}")

rmsF, KF, DF = calib(obj, img)                              # fx, fy 自由
rmsS, KS, DS = calib(obj, img, cv2.CALIB_FIX_ASPECT_RATIO)  # 強制 fx = fy
report("自由 fx,fy", rmsF, KF, DF)
report("fx = fy  ", rmsS, KS, DS)

errs = per_view(KS, DS)
print("\n每張誤差 (fx=fy 模型):")
for n, e in zip(used, errs): print(f"  {n}: {e:.3f} px")

th = 2 * np.median(errs)
keep = [k for k, e in enumerate(errs) if e <= th]
if len(keep) < len(errs) and len(keep) >= 10:
    print(f"\n剔除 {len(errs)-len(keep)} 張 (>{th:.2f}px) 後重算")
    obj = [obj[k] for k in keep]; img = [img[k] for k in keep]
    rmsS, KS, DS = calib(obj, img, cv2.CALIB_FIX_ASPECT_RATIO)
    report("fx = fy  ", rmsS, KS, DS)

np.savez(os.path.join(D_DIR, f"cam{name}_intrinsics_{size[0]}x{size[1]}.npz"),
         K=KS, D=DS, size=size, focus=165, rms=rmsS, K_free=KF, D_free=DF, rms_free=rmsF)
print("saved (fx=fy 版本為主)")
