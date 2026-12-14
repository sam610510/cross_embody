import numpy as np
def mat2quat(R):
    """旋轉矩陣 -> 四元數 (x, y, z, w)"""
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        w, x, y, z = s / 4, (R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2 * np.sqrt(1 + R[0,0] - R[1,1] - R[2,2])
        w, x, y, z = (R[2,1]-R[1,2])/s, s/4, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s
    elif R[1,1] > R[2,2]:
        s = 2 * np.sqrt(1 + R[1,1] - R[0,0] - R[2,2])
        w, x, y, z = (R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, s/4, (R[1,2]+R[2,1])/s
    else:
        s = 2 * np.sqrt(1 + R[2,2] - R[0,0] - R[1,1])
        w, x, y, z = (R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, s/4
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)
