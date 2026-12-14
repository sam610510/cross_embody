import rtde_receive, json, os
r = rtde_receive.RTDEReceiveInterface("192.168.1.30")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calib", "ur5e_poses.json")
poses = json.load(open(out)) if os.path.exists(out) else []
while True:
    if input(f"[{len(poses)}] move arm, Enter to save (q to quit): ").strip() == "q": break
    poses.append(dict(q=r.getActualQ(), tcp_base=r.getActualTCPPose()))
    json.dump(poses, open(out, "w"), indent=1)          # 每次都存
    print("  tcp(mm) =", [round(v*1000, 1) for v in poses[-1]["tcp_base"][:3]], "-> saved")
