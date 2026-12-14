# 基座相對磚縫的角度：沿同一條磚縫對準兩點，各按一次 Enter
import math, json, os, time
import rtde_receive
r = rtde_receive.RTDEReceiveInterface("192.168.1.30")
def read(label):
    input(f"{label}: 對準磚縫後按 Enter")
    p = r.getActualTCPPose(); x, y = p[0]*1000, p[1]*1000
    print(f"  ({x:.1f}, {y:.1f}) mm"); return x, y
A = read("A 點"); B = read("B 點 (同一條磚縫, 距離 A ≥ 40 cm)")
dx, dy = B[0]-A[0], B[1]-A[1]; L = math.hypot(dx, dy)
if L < 1: raise SystemExit("A、B 太近")
ang = math.degrees(math.atan2(dy, dx)); off = ((ang + 45) % 90) - 45
print(f"\n距離 = {L:.1f} mm")
print(f"磚縫在 base frame 的方向 = {ang:.2f}°")
print(f"相對最近 90° 倍數的偏差 = {off:+.2f}°")
print(f"1 mm 對點誤差 ≈ {math.degrees(1/L):.2f}°")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calib", "base_angle.json")
log = json.load(open(out)) if os.path.exists(out) else []
log.append(dict(time=time.strftime("%F %T"), A=A, B=B, angle=ang, offset=off))
json.dump(log, open(out, "w"), indent=1); print("已記錄到", out)
