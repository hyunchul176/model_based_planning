# -*- coding: utf-8 -*-
import argparse
import time
import math
import json
import sys
import select
import signal
import numpy as np
import random
from typing import Tuple, List

from integration.carla_bridge import CarlaBridge, BridgeConfig, carla
from integration.autonomous_vehicle import AutonomousVehicle

from control.controller_node import ControllerNode
from planning.local_planner import plan_local
from behavior.behavior_planner import Vehicle, BehaviorConfig, LANE_WIDTH, plan_behavior
from supervisor.supervisor import select_best_safe, SupervisorLimits
from behavior.behavior_presets import get_preset, apply_cost_weights

# ref centerline 및 좌표 변환/투영
from core.frenet_geom import (
    build_ref_centerline_ahead,
    project_xy_to_ref_sd,   # 좌(+)/우(-) 부호를 갖는 d 반환
    sd_to_xy,               # (필요 시 다른 부분에서 활용)
)

# (선택) 화면에 후보/최적 궤적을 그리고 싶을 때만 사용
try:
    from visualization.carla_viz import draw_lattice
except Exception:
    draw_lattice = None


# ---------- small utils ----------
def _parse_xy(s: str) -> Tuple[float, float]:
    if "," in s:
        x, y = s.split(",", 1)
    else:
        x, y = s.split()
    return float(x), float(y)

def _curvature_from_path(xs, ys) -> float:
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

def _estimate_lane_and_sd(world_map, ego_tf, other_tf):
    ex, ey = ego_tf.location.x, ego_tf.location.y
    ox, oy = other_tf.location.x, other_tf.location.y
    yaw = math.radians(ego_tf.rotation.yaw)
    dx, dy = ox - ex, oy - ey
    s_rel = dx * math.cos(yaw) + dy * math.sin(yaw)
    ego_wp = world_map.get_waypoint(ego_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    oth_wp = world_map.get_waypoint(other_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    lane_delta = 0
    if (ego_wp and oth_wp and ego_wp.road_id == oth_wp.road_id and ego_wp.section_id == oth_wp.section_id):
        lane_delta = oth_wp.lane_id - ego_wp.lane_id
    lane_idx = 1 + lane_delta
    d_abs = lane_idx * LANE_WIDTH
    return s_rel, d_abs, lane_idx

def _gather_others(world, ego_actor, world_map, radius: float = 120.0):
    others = []
    ego_tf = ego_actor.get_transform()
    for a in world.get_actors().filter("vehicle.*"):
        if a.id == ego_actor.id:
            continue
        if a.get_location().distance(ego_tf.location) > radius:
            continue
        s_rel, d_abs, _ = _estimate_lane_and_sd(world_map, ego_tf, a.get_transform())
        vel = a.get_velocity()
        v = (vel.x**2 + vel.y**2 + vel.z**2)**0.5
        if -80.0 <= s_rel <= 150.0:
            others.append(Vehicle(s=s_rel, d=d_abs, v=v))
    return others


def _spawn_surrounding_vehicles(bridge: CarlaBridge,
                                num_vehicles: int,
                                preset) -> List[AutonomousVehicle]:
    """
    Spawn surrounding vehicles around the ego vehicle.

    Args:
        bridge: CARLA bridge with ego vehicle already spawned
        num_vehicles: Number of vehicles to spawn
        preset: Behavior preset for the vehicles

    Returns:
        List of AutonomousVehicle instances
    """
    if num_vehicles <= 0:
        return []

    surrounding_vehicles = []
    ego_tf = bridge.ego.get_transform()
    ego_wp = bridge.map.get_waypoint(
        ego_tf.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )

    if not ego_wp:
        print("[WARN] Could not find waypoint for ego vehicle")
        return []

    # Define spawn configurations: (lane_delta, distance_offset)
    # lane_delta: +1 = left, -1 = right, 0 = same lane
    # distance_offset: >0 = ahead, <0 = behind
    spawn_configs = [
        (0, 40.0),   # Same lane, ahead
        (+1, 50.0),  # Left lane, ahead
        (-1, 50.0),  # Right lane, ahead
        (0, -30.0),  # Same lane, behind
        (+1, -40.0), # Left lane, behind
        (-1, -40.0), # Right lane, behind
        (0, 80.0),   # Same lane, far ahead
        (+1, 90.0),  # Left lane, far ahead
        (-1, 90.0),  # Right lane, far ahead
        (0, -60.0),  # Same lane, far behind
    ]

    bp_lib = bridge.world.get_blueprint_library()
    # Use variety of vehicle models
    vehicle_models = [
        "vehicle.audi.a2",
        "vehicle.audi.tt",
        "vehicle.bmw.grandtourer",
        "vehicle.chevrolet.impala",
        "vehicle.dodge.charger_2020",
        "vehicle.toyota.prius",
    ]

    for i in range(min(num_vehicles, len(spawn_configs))):
        lane_delta, s_offset = spawn_configs[i]

        try:
            # Get target waypoint
            target_wp = ego_wp

            # Shift to target lane
            for _ in range(abs(lane_delta)):
                next_wp = target_wp.get_left_lane() if lane_delta > 0 else target_wp.get_right_lane()
                if not next_wp or next_wp.lane_type != carla.LaneType.Driving:
                    break
                target_wp = next_wp

            # Move along the lane
            dist = max(5.0, abs(s_offset))
            if s_offset >= 0:
                wps = target_wp.next(dist)
            else:
                wps = target_wp.previous(dist)

            if not wps:
                continue

            spawn_wp = wps[0]
            spawn_tf = carla.Transform(
                spawn_wp.transform.location,
                spawn_wp.transform.rotation
            )
            spawn_tf.location.z += 1.2  # Lift up slightly to avoid collision

            # Select vehicle blueprint
            model = vehicle_models[i % len(vehicle_models)]
            bp = bp_lib.filter(model)[0] if bp_lib.filter(model) else bp_lib.filter("vehicle.*")[0]

            # Spawn vehicle
            actor = bridge.world.try_spawn_actor(bp, spawn_tf)

            if actor:
                actor.set_autopilot(False)  # Disable autopilot

                # Determine initial lane index
                lane_idx = 1 + lane_delta  # 0=right, 1=center, 2=left
                lane_idx = max(0, min(2, lane_idx))  # Clamp to valid range

                # Create autonomous vehicle
                auto_vehicle = AutonomousVehicle(
                    actor=actor,
                    preset=preset,
                    initial_lane_idx=lane_idx,
                    is_ego=False
                )
                surrounding_vehicles.append(auto_vehicle)
                print(f"[spawn] Vehicle {i+1}/{num_vehicles} spawned at lane_delta={lane_delta}, offset={s_offset:.1f}m")

                # Small delay to avoid spawn collisions
                time.sleep(0.02)

        except Exception as e:
            print(f"[WARN] Failed to spawn vehicle {i+1}: {e}")
            continue

    print(f"[spawn] Successfully spawned {len(surrounding_vehicles)}/{num_vehicles} surrounding vehicles")
    return surrounding_vehicles


# ---------- main loop ----------
def run_agent(seconds: float = 60.0,
              spawn_spec: str | None = None,
              host: str = "127.0.0.1",
              port: int = 2000,
              town: str | None = None,
              spectator_follow: bool = False,
              log_every: float = 1.0,
              driving_style: str = "normal",
              passive_clock: bool = False,
              follow_toggle_stdin: bool = False,
              draw_debug_lines: bool = False,  # ★ 기본 OFF (밝기 제거)
              draw_lattice_debug: bool = False, # ★ 기본 OFF (원하면 True로)
              num_surrounding: int = 0  # Number of surrounding vehicles with model-based control
              ):
    if carla is None:
        print("[main_agent] CARLA not available.")
        return

    preset = get_preset(driving_style)
    apply_cost_weights(preset.cost_weights)

    cfg = BridgeConfig(host=host, port=port, town=town, spawn_spec=spawn_spec)
    bridge = CarlaBridge(cfg)
    bridge.connect()

    # Seed for reproducibility
    random.seed(42)

    try:
        bridge.ensure_ego()

        # Create ego autonomous vehicle
        ego_vehicle = AutonomousVehicle(
            actor=bridge.ego,
            preset=preset,
            initial_lane_idx=1,
            is_ego=True
        )

        # Spawn surrounding vehicles with model-based control
        surrounding_vehicles = _spawn_surrounding_vehicles(bridge, num_surrounding, preset)
        all_autonomous = [ego_vehicle] + surrounding_vehicles

        print(f"[main_agent] Running with {len(all_autonomous)} autonomous vehicles "
              f"(1 ego + {len(surrounding_vehicles)} surrounding)")

        follow_on = bool(spectator_follow)
        bridge.set_spectator_follow(follow_on)

        t_end = None if seconds < 0 else (time.time() + seconds)
        t_next = 0.0
        loop_cnt = 0

        # Get all vehicle actors for collision detection
        def get_all_vehicle_actors():
            return bridge.world.get_actors().filter("vehicle.*")

        while True:
            loop_t0 = time.time()
            if t_end and time.time() >= t_end:
                print("[main_agent] Reached time limit, exiting.")
                break

            loop_cnt += 1

            if follow_on:
                bridge.update_spectator_follow()

            # Get all vehicle actors for each agent to detect
            all_vehicle_actors = list(get_all_vehicle_actors())

            # Plan and control for ALL autonomous vehicles
            for vehicle in all_autonomous:
                try:
                    result = vehicle.plan_and_control(
                        world=bridge.world,
                        world_map=bridge.map,
                        all_vehicles=all_vehicle_actors,
                        dt=cfg.fixed_delta,
                        horizon_m=60.0,
                        draw_lattice_debug=draw_lattice_debug  # Draw for all vehicles
                    )

                    # Apply control
                    vehicle.apply_control(
                        result['steer'],
                        result['throttle'],
                        result['brake']
                    )

                    # Optional: draw debug lines for ego vehicle
                    if vehicle.is_ego and draw_debug_lines:
                        try:
                            dbg = bridge.world.debug
                            wx, wy = result['wx'], result['wy']
                            col_line = carla.Color(10, 15, 10, 6)
                            for i in range(len(wx) - 1):
                                a = carla.Location(x=float(wx[i]), y=float(wy[i]), z=1.0)
                                b = carla.Location(x=float(wx[i+1]), y=float(wy[i+1]), z=1.0)
                                dbg.draw_line(a, b, thickness=0.012, color=col_line, life_time=0.8)
                        except Exception:
                            pass

                except Exception as e:
                    if vehicle.is_ego:
                        print(f"[ERROR] Ego vehicle planning/control failed: {e}")
                    # Continue even if one vehicle fails
                    continue

            # Tick simulation ONCE after all vehicles have been controlled
            if passive_clock:
                bridge.world.wait_for_tick()
            else:
                bridge.tick()

            # Logging
            if log_every and time.time() >= t_next:
                ego_st = ego_vehicle.get_state()
                print(f"[agent:{driving_style}] loop={loop_cnt} "
                      f"total_vehicles={len(all_autonomous)} "
                      f"ego_v={ego_st.v:.2f} "
                      f"ego_mode={ego_vehicle.last_mode} "
                      f"ego_lane={ego_vehicle.lane_idx} "
                      f"ego_empty_cnt={ego_vehicle.empty_local_cnt}")
                t_next = time.time() + log_every

            # Sleep to maintain real-time pacing
            elapsed = time.time() - loop_t0
            sleep = max(0.0, cfg.fixed_delta - elapsed)
            if sleep > 0:
                time.sleep(sleep)

    finally:
        bridge.teardown()


# REMOVE OLD LOOP CODE - keeping only the structure above
def _old_run_agent_backup():
    """
    This is the old single-vehicle loop code, kept for reference.
    The new multi-vehicle loop is implemented above.
    """
    pass
    # Old code removed - see git history if needed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spawn", help='스폰 위치 지정: "idx:12" 또는 "xy:x,y[,yaw]"', default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--town", default=None)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--spectator_follow", action="store_true")
    p.add_argument("--follow_toggle_stdin", action="store_true")
    p.add_argument("--log_every", type=float, default=1.0)
    p.add_argument("--driving_style", choices=["conservative", "normal", "aggressive"], default="normal")
    p.add_argument("--passive_clock", action="store_true")
    # 디버그 라인/래티스 시각화 플래그 (기본 OFF)
    p.add_argument("--draw_debug_lines", action="store_true")
    p.add_argument("--draw_lattice_debug", action="store_true")
    # NEW: Number of surrounding vehicles
    p.add_argument("--num_surrounding", type=int, default=0,
                   help="Number of surrounding vehicles to spawn with model-based control (default: 0)")
    a = p.parse_args()

    # 사용자가 'x,y' 형태로 주면 'xy:x,y'로 보정
    spawn_spec = a.spawn
    if spawn_spec and (':' not in spawn_spec):
        spawn_spec = f"xy:{spawn_spec}"

    run_agent(seconds=a.seconds, spawn_spec=spawn_spec, host=a.host, port=a.port, town=a.town,
              spectator_follow=a.spectator_follow, log_every=a.log_every,
              driving_style=a.driving_style, passive_clock=a.passive_clock,
              follow_toggle_stdin=a.follow_toggle_stdin,
              draw_debug_lines=a.draw_debug_lines,
              draw_lattice_debug=a.draw_lattice_debug,
              num_surrounding=a.num_surrounding)


if __name__ == "__main__":
    main()
