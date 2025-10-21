from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class TwoPointStanleyParams:
    k: float = 1.0
    lookahead_time: float = 0.6

class TwoPointStanley:
    def __init__(self, p: TwoPointStanleyParams):
        self.p = p

    def steer(self, state, wx, wy, hd, dt):
        x, y, yaw, v = state
        if len(wx) < 2: return 0.0
        # nearest index
        dx = wx - x; dy = wy - y
        dist = dx*dx + dy*dy
        i = int(dist.argmin())
        # crosstrack error sign using heading normal
        e = np.hypot(wx[i]-x, wy[i]-y)
        yaw_path = hd[i]
        nx, ny = -np.sin(yaw_path), np.cos(yaw_path)
        sign = np.sign((wx[i]-x)*nx + (wy[i]-y)*ny)
        e *= sign
        # lookahead target
        Ld = max(2.0, v*self.p.lookahead_time)
        step = max(1, int(Ld / max(1e-3, np.hypot(wx[1]-wx[0], wy[1]-wy[0]))))
        j = min(len(wx)-1, i + step)
        yaw_target = hd[j]
        # heading error
        th_e = np.arctan2(np.sin(yaw_target - yaw), np.cos(yaw_target - yaw))
        delta = th_e + np.arctan2(self.p.k * e, max(0.1, v))
        return float(np.clip(delta, -1.2, 1.2))