from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy.interpolate import CubicSpline

@dataclass
class Centerline:
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray

class FrenetMap:
    def __init__(self, cl: Centerline, closed: bool=False):
        self.cl = cl
        bc = 'periodic' if closed else 'not-a-knot'
        # for periodic spline, enforce exact periodic endpoints
        s = cl.s.copy()
        x = cl.x.copy()
        y = cl.y.copy()
        if bc == 'periodic':
            x[-1] = x[0]; y[-1] = y[0]
        self.sx = CubicSpline(s, x, bc_type=bc)
        self.sy = CubicSpline(s, y, bc_type=bc)
        self.closed = closed
        self.s_max = float(s[-1])

    def from_frenet(self, s: float, d: float):
        if self.closed:
            s = s % self.s_max
        sx = self.sx(s); sy = self.sy(s)
        dx = self.sx(s, 1); dy = self.sy(s, 1)
        # normal to centerline
        nx, ny = -dy, dx
        n = max(1e-9, (nx**2 + ny**2)**0.5)
        nx /= n; ny /= n
        return float(sx + d*nx), float(sy + d*ny)

    def to_frenet(self, x: float, y: float, guess_s: float=None):
        # simple 1D search around guess or entire s for nearest point
        if guess_s is None:
            grid = np.linspace(0.0, self.s_max, 200)
        else:
            lo = max(0.0, (guess_s - 20.0))
            hi = min(self.s_max, (guess_s + 20.0))
            grid = np.linspace(lo, hi, 100)
        cx = self.sx(grid); cy = self.sy(grid)
        d2 = (cx - x)**2 + (cy - y)**2
        i = int(np.argmin(d2))
        s0 = float(grid[i])
        # refine by small gradient steps
        for _ in range(8):
            dx = self.sx(s0, 1); dy = self.sy(s0, 1)
            ddx = self.sx(s0, 2); ddy = self.sy(s0, 2)
            rx = self.sx(s0) - x; ry = self.sy(s0) - y
            f = rx*dx + ry*dy
            fp = dx*dx + dy*dy + rx*ddx + ry*ddy
            s0 -= f / (fp + 1e-6)
            if self.closed:
                s0 %= self.s_max
            else:
                s0 = float(np.clip(s0, 0.0, self.s_max))
        # compute lateral offset
        tx, ty = self.sx(s0,1), self.sy(s0,1)
        nx, ny = -ty, tx
        n = max(1e-9, (nx**2 + ny**2)**0.5)
        nx/=n; ny/=n
        d = (x - self.sx(s0))*nx + (y - self.sy(s0))*ny
        return s0, float(d)