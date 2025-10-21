from __future__ import annotations
from dataclasses import dataclass

@dataclass
class EgoState:
    x: float
    y: float
    yaw: float  # radians
    v: float    # m/s