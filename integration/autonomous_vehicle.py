# -*- coding: utf-8 -*-
"""
Autonomous Vehicle Agent
- Encapsulates planning, behavior, and control for a single vehicle
- Can be used for both ego and surrounding vehicles
"""

from __future__ import annotations
import math
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

try:
    import carla
except ImportError:
    carla = None

from core.types import EgoState
from control.controller_node import ControllerNode
from planning.local_planner import plan_local
from behavior.behavior_planner import Vehicle, BehaviorConfig, LANE_WIDTH, plan_behavior
from behavior.behavior_presets import StylePreset
from core.frenet_geom import build_ref_centerline_ahead, project_xy_to_ref_sd

try:
    from visualization.carla_viz import draw_lattice
except Exception:
    draw_lattice = None


@dataclass
class VehicleState:
    """Current state of a vehicle"""
    x: float
    y: float
    yaw: float  # radians
    v: float    # m/s

    def to_ego_state(self) -> EgoState:
        return EgoState(self.x, self.y, self.yaw, self.v)


class AutonomousVehicle:
    """
    Autonomous vehicle agent with model-based planning, behavior, and control.
    Can be used for both ego vehicle and surrounding vehicles.
    """

    def __init__(self,
                 actor: carla.Actor,
                 preset: StylePreset,
                 initial_lane_idx: int = 1,
                 is_ego: bool = False):
        """
        Args:
            actor: CARLA vehicle actor
            preset: Style preset (conservative/normal/aggressive)
            initial_lane_idx: Initial lane index (0=right, 1=center, 2=left)
            is_ego: Whether this is the ego vehicle (for logging)
        """
        self.actor = actor
        self.preset = preset
        self.lane_idx = initial_lane_idx
        self.is_ego = is_ego

        # Control components
        self.controller = ControllerNode()

        # State tracking
        self.empty_local_cnt = 0
        self.last_mode = "none"

    def get_state(self) -> VehicleState:
        """Get current vehicle state"""
        tf = self.actor.get_transform()
        vel = self.actor.get_velocity()
        v = (vel.x**2 + vel.y**2 + vel.z**2)**0.5
        yaw = math.radians(tf.rotation.yaw)
        return VehicleState(tf.location.x, tf.location.y, yaw, v)

    def get_transform(self):
        """Get CARLA transform"""
        return self.actor.get_transform()

    def plan_and_control(self,
                        world,
                        world_map,
                        all_vehicles: List[carla.Actor],
                        dt: float = 0.05,
                        horizon_m: float = 60.0,
                        draw_lattice_debug: bool = False) -> dict:
        """
        Plan trajectory and compute control commands.

        Args:
            world: CARLA world
            world_map: CARLA map
            all_vehicles: List of all vehicle actors (for collision detection)
            dt: Time step
            horizon_m: Planning horizon in meters

        Returns:
            dict with keys: 'steer', 'throttle', 'brake', 'mode', 'v_ref', 'lane_idx'
        """
        st = self.get_state()
        ego_tf = self.get_transform()

        # Default fallback values
        wx, wy, hd = [], [], []
        used_mode = "straight-fallback"
        v_ref = self.preset.behavior_cfg.v_ref

        try:
            # 1) Build reference centerline ahead
            ref_center = build_ref_centerline_ahead(
                world, ego_tf, horizon_m=horizon_m, ds=0.5
            )

            # 2) Project ego to Frenet frame
            s_e, d_e = project_xy_to_ref_sd(ref_center, st.x, st.y)
            d0 = float(d_e)

            # 3) Gather other vehicles in Frenet frame
            others = self._gather_others(all_vehicles, world_map, ego_tf, st.yaw)

            # 4) Behavior planning (decide lane and target speed)
            ego_frenet = Vehicle(s=0.0, d=self.lane_idx * LANE_WIDTH, v=st.v)
            beh = plan_behavior(ego_frenet, self.lane_idx, others, self.preset.behavior_cfg)
            self.lane_idx = int(beh["target_lane"])
            v_ref_beh = float(beh["v_ref"])

            # 5) Lattice planning
            best_idx, best_traj, costs, candidates = plan_local(
                s0=0.0, v0=st.v, a0=0.0, d0=d0,
                cfg_planner=dict(
                    T=3.0,
                    Ns=8,
                    Nd=7,
                    d_max=1.2 * LANE_WIDTH,
                    d_center=(d0 + 0.8 * ((self.lane_idx * LANE_WIDTH) - d0)),
                    proximity_cost_weight=0.4,
                    proximity_threshold=8.0
                ),
                limits=dict(
                    v_max=max(self.preset.behavior_cfg.v_ref, 6.0),
                    a_max=self.preset.behavior_cfg.idm.a_max,
                    j_max=5.0,
                    kappa_max=0.3
                ),
                weights=dict(
                    w_smooth=1.0,
                    w_kappa=1.0,
                    w_progress=-1.0,
                    w_lateral=0.2
                ),
                ref_centerline=ref_center,
                others_sd=[(o.s, o.d) for o in others],
                ego_radius=1.15,
                oth_radius=1.15
            )

            # 6) Extract trajectory or fallback to straight
            if best_traj is None:
                wx, wy, hd = self._fallback_straight(st)
                self.empty_local_cnt += 1
                used_mode = "straight-fallback"
            else:
                wx = list(best_traj.get("x", []))
                wy = list(best_traj.get("y", []))
                hd = list(best_traj.get("yaw", []))

                if not hd or len(hd) != len(wx):
                    if len(wx) >= 2:
                        hd = [math.atan2(wy[i+1] - wy[i], wx[i+1] - wx[i])
                              for i in range(len(wx) - 1)]
                        hd.append(hd[-1])
                    else:
                        hd = [st.yaw for _ in wx]

                self.empty_local_cnt = 0
                used_mode = "lattice"

                # 6.5) Optional: draw lattice debug visualization
                if draw_lattice_debug and draw_lattice is not None:
                    try:
                        # Ego vehicle: more visible, surrounding: more subtle
                        if self.is_ego:
                            draw_lattice(world, ego_tf, candidates, best_idx,
                                       life_time=0.8, max_draw=15)
                        else:
                            # Surrounding vehicles: fewer lines, shorter life
                            draw_lattice(world, ego_tf, candidates, best_idx,
                                       life_time=0.4, max_draw=8)
                    except Exception:
                        pass

            # 7) Curvature-limited speed cap
            kappa_max = self._curvature_from_path(wx, wy)
            v_cap_curve = (self.preset.a_lat_max / (kappa_max + 1e-3)) ** 0.5
            v_ref = float(min(v_ref_beh, self.preset.behavior_cfg.v_ref, v_cap_curve))

        except Exception as e:
            # Fallback on any error
            if self.is_ego:
                print(f"[WARN] planning error for vehicle {self.actor.id}: {e}")
            wx, wy, hd = self._fallback_straight(st)
            self.empty_local_cnt += 1
            used_mode = "straight-fallback"

        # 8) Compute control commands
        cmds = self.controller.step(
            dt, st.to_ego_state(),
            np.array(wx), np.array(wy), np.array(hd), v_ref
        )

        self.last_mode = used_mode

        return {
            'steer': cmds['steer'],
            'throttle': cmds['throttle'],
            'brake': cmds['brake'],
            'mode': used_mode,
            'v_ref': v_ref,
            'lane_idx': self.lane_idx,
            'wx': wx,
            'wy': wy,
            'hd': hd,
            'kappa_max': kappa_max if 'kappa_max' in locals() else 0.0
        }

    def apply_control(self, steer: float, throttle: float, brake: float):
        """Apply control commands to the vehicle"""
        self.actor.apply_control(
            carla.VehicleControl(
                steer=float(steer),
                throttle=float(throttle),
                brake=float(brake)
            )
        )

    def _gather_others(self,
                      all_vehicles: List[carla.Actor],
                      world_map,
                      ego_tf,
                      ego_yaw: float,
                      radius: float = 120.0) -> List[Vehicle]:
        """Gather other vehicles in Frenet frame"""
        others = []
        ex, ey = ego_tf.location.x, ego_tf.location.y

        for actor in all_vehicles:
            if actor.id == self.actor.id:
                continue

            loc = actor.get_location()
            if loc.distance(ego_tf.location) > radius:
                continue

            # Compute relative position
            dx, dy = loc.x - ex, loc.y - ey
            s_rel = dx * math.cos(ego_yaw) + dy * math.sin(ego_yaw)

            # Estimate lane
            ego_wp = world_map.get_waypoint(
                ego_tf.location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving
            )
            oth_wp = world_map.get_waypoint(
                loc,
                project_to_road=True,
                lane_type=carla.LaneType.Driving
            )

            lane_delta = 0
            if (ego_wp and oth_wp and
                ego_wp.road_id == oth_wp.road_id and
                ego_wp.section_id == oth_wp.section_id):
                lane_delta = oth_wp.lane_id - ego_wp.lane_id

            lane_idx = 1 + lane_delta
            d_abs = lane_idx * LANE_WIDTH

            # Get velocity
            vel = actor.get_velocity()
            v = (vel.x**2 + vel.y**2 + vel.z**2)**0.5

            if -80.0 <= s_rel <= 150.0:
                others.append(Vehicle(s=s_rel, d=d_abs, v=v))

        return others

    def _fallback_straight(self, st: VehicleState) -> Tuple[List[float], List[float], List[float]]:
        """Generate straight-line fallback trajectory"""
        fwd = np.array([math.cos(st.yaw), math.sin(st.yaw)])
        base = np.array([st.x, st.y])
        pts = [base + i * 2.0 * fwd for i in range(1, 41)]
        wx = [p[0] for p in pts]
        wy = [p[1] for p in pts]
        hd = [st.yaw for _ in wx]
        return wx, wy, hd

    @staticmethod
    def _curvature_from_path(xs, ys) -> float:
        """Compute maximum curvature from path"""
        x = np.asarray(xs, dtype=float)
        y = np.asarray(ys, dtype=float)
        if x.size < 3:
            return 0.0
        dx = np.gradient(x)
        dy = np.gradient(y)
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)
        denom = (dx * dx + dy * dy) ** 1.5 + 1e-6
        kappa = np.abs(dx * ddy - dy * ddx) / denom
        kappa = np.nan_to_num(kappa, nan=0.0, posinf=0.0, neginf=0.0)
        return float(np.max(kappa))
