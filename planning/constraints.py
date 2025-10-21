from __future__ import annotations
import numpy as np

def check_speed(sample, v_max: float):
    return np.all(sample["v"] <= (v_max + 1e-6))

def check_accel(sample, a_max: float):
    return np.all(np.abs(sample["a"]) <= (a_max + 1e-6))

def check_jerk(sample, j_max: float):
    return np.all(np.abs(sample["j"]) <= (j_max + 1e-6))

def check_curvature(sample, kappa_max: float, assume_straight: bool=False):
    # approximate curvature from (s,d)
    s = sample["s"]; d = sample["d"]
    x = s; y = d
    dx = np.gradient(x); dy = np.gradient(y)
    ddx = np.gradient(dx); ddy = np.gradient(dy)
    denom = (dx*dx + dy*dy)**1.5 + 1e-6
    kappa = np.abs(dx*ddy - dy*ddx)/denom
    mask = kappa <= (kappa_max + 1e-6)
    return dict(mask_kappa=mask, kappa=kappa)

def filter_hard(samples, limits, assume_straight: bool=False):
    out = []
    for s in samples:
        if not check_speed(s, limits["v_max"]): continue
        if not check_accel(s, limits["a_max"]): continue
        if not check_jerk(s, limits["j_max"]): continue
        cur = check_curvature(s, limits["kappa_max"], assume_straight=assume_straight)
        if not np.all(cur["mask_kappa"]): continue
        out.append(s)
    return out