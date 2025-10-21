from __future__ import annotations
import numpy as np
from .lat_controller import TwoPointStanley, TwoPointStanleyParams
from .lon_controller import PIDLongitudinal, PIDParams

class ControllerNode:
    def __init__(self):
        self.lat = TwoPointStanley(TwoPointStanleyParams(k=1.2, lookahead_time=0.6))
        self.lon = PIDLongitudinal(PIDParams(kp=0.6, ki=0.0, kd=0.05))

    def step(self, dt, state, wx, wy, hd, v_ref):
        steer = self.lat.steer((state.x, state.y, state.yaw, state.v), wx, wy, hd, dt)
        throttle, brake = self.lon.step(state.v, v_ref, dt)
        return {"steer": steer, "throttle": throttle, "brake": brake}