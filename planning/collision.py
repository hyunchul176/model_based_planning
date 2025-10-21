from __future__ import annotations

def circle_collision(px, py, others_xy, ego_r=1.2, oth_r=1.2):
    for ox, oy in others_xy:
        if (px-ox)**2 + (py-oy)**2 <= (ego_r + oth_r)**2:
            return True
    return False

import numpy as np

def any_point_collides_sd(s_arr, d_arr, others_sd, ego_radius=1.1, oth_radius=1.1):
    if s_arr is None or d_arr is None or len(s_arr)==0 or not others_sd:
        return False
    s_arr = np.asarray(s_arr, dtype=float)
    d_arr = np.asarray(d_arr, dtype=float)
    rsum2 = (float(ego_radius)+float(oth_radius))**2
    for os, od in others_sd:
        ds = s_arr - float(os)
        dd = d_arr - float(od)
        if np.any(ds*ds + dd*dd <= rsum2):
            return True
    return False

def min_clearance_sd(s_arr, d_arr, others_sd):
    if s_arr is None or d_arr is None or len(s_arr)==0 or not others_sd:
        return float('inf')
    s_arr = np.asarray(s_arr, dtype=float)
    d_arr = np.asarray(d_arr, dtype=float)
    dmin = float('inf')
    for os, od in others_sd:
        ds = s_arr - float(os)
        dd = d_arr - float(od)
        v = np.min(np.hypot(ds, dd))
        if v < dmin:
            dmin = float(v)
    return dmin
