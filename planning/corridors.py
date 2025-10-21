from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Corridor:
    lane_idx: int
    d_center: float
    width: float = 3.5

def in_corridor(d: float, cor: Corridor) -> bool:
    return abs(d - cor.d_center) <= 0.5*cor.width + 1e-6