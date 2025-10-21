from __future__ import annotations
import numpy as np

def predict_cv(p0, v, t):
    t = np.asarray(t, dtype=float)
    return p0 + v * t