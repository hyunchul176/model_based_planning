from __future__ import annotations
from dataclasses import dataclass

@dataclass
class PIDParams:
    kp: float = 0.6
    ki: float = 0.0
    kd: float = 0.05
    i_max: float = 0.5

class PIDLongitudinal:
    def __init__(self, p: PIDParams):
        self.p = p
        self.ei = 0.0
        self.prev = None

    def step(self, v, v_ref, dt):
        e = v_ref - v
        self.ei += e * dt
        self.ei = max(-self.p.i_max, min(self.p.i_max, self.ei))
        ed = 0.0 if self.prev is None else (e - self.prev)/max(1e-3, dt)
        self.prev = e
        a_cmd = self.p.kp*e + self.p.ki*self.ei + self.p.kd*ed
        throttle = max(0.0, min(1.0, a_cmd * 0.2))
        brake = 0.0 if a_cmd >= 0.0 else max(0.0, min(1.0, -a_cmd * 0.3))
        return throttle, brake