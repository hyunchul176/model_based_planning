from __future__ import annotations
from dataclasses import dataclass

@dataclass
class IDMParams:
    v0: float = 20.0
    a_max: float = 2.0
    b: float = 3.0
    T: float = 1.2
    s0: float = 2.0
    delta: float = 4.0

def desired_gap(v: float, dv: float, p: IDMParams) -> float:
    return p.s0 + max(0.0, v * p.T + (v * dv) / (2.0 * (p.a_max**0.5) * (p.b**0.5) + 1e-9))

def idm_accel(v: float, s: float, dv: float, p: IDMParams) -> float:
    a_free = (1.0 - (v / max(1e-6, p.v0))**p.delta)
    s_star = desired_gap(v, dv, p)
    a_int = (s_star / max(1e-6, s))**2
    return p.a_max * (a_free - a_int)