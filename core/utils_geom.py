import numpy as np

def angle_diff(a, b):
    d = a - b
    return np.arctan2(np.sin(d), np.cos(d))

def curvature_from_xy(xy):
    x = np.asarray([p[0] for p in xy], dtype=float)
    y = np.asarray([p[1] for p in xy], dtype=float)
    if x.size < 3: return 0.0
    dx = np.gradient(x); dy = np.gradient(y)
    ddx = np.gradient(dx); ddy = np.gradient(dy)
    denom = (dx*dx + dy*dy)**1.5 + 1e-6
    kappa = np.abs(dx*ddy - dy*ddx)/denom
    kappa = np.nan_to_num(kappa, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.max(kappa))