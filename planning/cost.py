from __future__ import annotations
import numpy as np

def path_cost(sample, w):
    # smoothness via lateral accel/jerk, curvature proxy using d''
    d = sample["d"]
    dd = np.gradient(np.gradient(d))
    c_smooth = np.trapz(dd*dd, dx=sample["t"][1]-sample["t"][0])
    c_kappa  = np.trapz(np.abs(dd), dx=sample["t"][1]-sample["t"][0])
    c_progress = -sample["s"][-1]
    c_lat = np.trapz(d*d, dx=sample["t"][1]-sample["t"][0])
    return (w["w_smooth"]*c_smooth +
            w["w_kappa"]*c_kappa +
            w["w_progress"]*c_progress +
            w["w_lateral"]*c_lat)