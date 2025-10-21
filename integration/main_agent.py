# -*- coding: utf-8 -*-
import argparse
import time
import math
import json
import sys
import select
import signal
import numpy as np
from typing import Tuple

from integration.carla_bridge import CarlaBridge, BridgeConfig, carla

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
              nav_start: str | None = None,
              nav_goal: str | None = None,
              route_checkpoints: str | None = None,
              teleport_to_start: bool = False,
              draw_route: bool = False,
              nav_mode: str = "corridor",
              draw_debug_lines: bool = False,  # ★ 기본 OFF (밝기 제거)
              draw_lattice_debug: bool = False # ★ 기본 OFF (원하면 True로)
              ):
    if carla is None:
        print("[main_agent] CARLA not available.")
        return

    driving_style = "normal"
    preset = get_preset(driving_style)
    apply_cost_weights(preset.cost_weights)

    cfg = BridgeConfig(host=host, port=port, town=town, spawn_spec=spawn_spec)
    bridge = CarlaBridge(cfg)
    bridge.connect()

    try:
        bridge.ensure_ego()

        follow_on = bool(spectator_follow)
        bridge.set_spectator_follow(follow_on)

        ctrl = ControllerNode()
        behavior_cfg: BehaviorConfig = preset.behavior_cfg
        limits = SupervisorLimits()
        limits.v_max = max(getattr(limits, "v_max", 20.0), behavior_cfg.v_ref)

        # (글로벌 네비게이션은 사용하지 않음)
        if route_checkpoints or (nav_start and nav_goal):
            print("[main_agent] Global route options provided but not used in this mode.")

        t_end = None if seconds < 0 else (time.time() + seconds)
        t_next = 0.0
        lane_idx = 1
        empty_local_cnt = 0

        while True:
            loop_t0 = time.time()
            if t_end and time.time() >= t_end:
                print("[main_agent] Reached time limit, exiting.")
                break

            st = bridge.get_state()
            ego_tf = bridge.ego.get_transform()
            if follow_on:
                bridge.update_spectator_follow()

            # === 로컬 플래닝 (Ref centerline 기반) ===
            used_mode = "lattice"
            wx, wy, hd = [], [], []

            try:
                # 1) ref centerline 생성
                ref_center = build_ref_centerline_ahead(bridge.world, ego_tf, horizon_m=60.0, ds=0.5)

                # 2) 에고를 ref에 정사영 → (s_e, d_e), d_e 부호 포함(좌 + / 우 -)
                s_e, d_e = project_xy_to_ref_sd(ref_center, st.x, st.y)

                # 3) d0 = 현재 lateral 오프셋(d_e)로 설정 (옆 차선/벽으로 튀는 현상 방지)
                d0 = float(d_e)

                # 4) lattice 계획
                limits = SupervisorLimits()
                limits.v_max = float(max(behavior_cfg.v_ref, 6.0))
                # --- gather others & early behavior to bias lateral sampling ---
                others = _gather_others(bridge.world, bridge.ego, bridge.map)
                ego_frenet = Vehicle(s=0.0, d=lane_idx * LANE_WIDTH, v=st.v)
                _beh_tmp = plan_behavior(ego_frenet, lane_idx, others, behavior_cfg)
                lane_idx = int(_beh_tmp["target_lane"])
                v_ref_beh = float(_beh_tmp["v_ref"])

                best_idx, best_traj, costs, candidates = plan_local(
                    s0=0.0, v0=st.v, a0=0.0, d0=d0,
                    cfg_planner=dict(T=3.0, Ns=8, Nd=7, d_max=1.2 * LANE_WIDTH, d_center=(d0 + 0.8*((lane_idx*LANE_WIDTH) - d0)), proximity_cost_weight=0.4, proximity_threshold=8.0),  # 좌/우 범위를 차선폭의 45%로 축소
                    limits=dict(v_max=limits.v_max, a_max=limits.a_max,
                                j_max=limits.j_max, kappa_max=limits.kappa_max),
                    weights=dict(w_smooth=1.0, w_kappa=1.0,
                                 w_progress=-1.0, w_lateral=0.2),
                    ref_centerline=ref_center,
                    others_sd=[(o.s, o.d) for o in others],
                    ego_radius=1.15, oth_radius=1.15
                )

                if best_traj is None:
                    # 5) fallback: 직진
                    fwd = np.array([math.cos(st.yaw), math.sin(st.yaw)])
                    base = np.array([st.x, st.y])
                    pts = [base + i * 2.0 * fwd for i in range(1, 41)]
                    wx = [p[0] for p in pts]
                    wy = [p[1] for p in pts]
                    hd = [st.yaw for _ in wx]
                    empty_local_cnt += 1
                    used_mode = "straight-fallback"
                    candidates = []
                    best_idx = -1
                else:
                    # 6) 로컬 플래너가 채운 x,y,yaw를 그대로 사용 (재변환 금지)
                    wx = list(best_traj.get("x", []))
                    wy = list(best_traj.get("y", []))
                    hd = list(best_traj.get("yaw", []))
                    if not hd or len(hd) != len(wx):
                        if len(wx) >= 2:
                            hd = [math.atan2(wy[i+1] - wy[i], wx[i+1] - wx[i]) for i in range(len(wx) - 1)]
                            hd.append(hd[-1])
                        else:
                            hd = [st.yaw for _ in wx]
                    empty_local_cnt = 0

                    # 7) (옵션) lattice 후보/최적 시각화 — 기본 OFF (밝기 제거)
                    if draw_lattice_debug and draw_lattice is not None:
                        try:
                            # carla_viz.py 내부 색상/알파를 충분히 낮게 설정해둔 버전 사용 권장
                            draw_lattice(bridge.world, ego_tf, candidates, best_idx, life_time=0.8)
                        except Exception:
                            pass

            except Exception as e:
                print(f"[WARN] planning error: {e}")
                used_mode = "straight-fallback"
                fwd = np.array([math.cos(st.yaw), math.sin(st.yaw)])
                base = np.array([st.x, st.y])
                pts = [base + i * 2.0 * fwd for i in range(1, 41)]
                wx = [p[0] for p in pts]
                wy = [p[1] for p in pts]
                hd = [st.yaw for _ in wx]
                empty_local_cnt += 1

            # === (옵션) 디버그 라인 — 기본 OFF (밝기 제거)
            if draw_debug_lines:
                try:
                    dbg = bridge.world.debug
                    # 매우 어둡고 얇게, 깜빡임 줄이기
                    col_line = carla.Color(10, 15, 10, 6)  # 저채도/낮은 알파
                    col_text = carla.Color(20, 30, 20, 8)
                    for i in range(len(wx) - 1):
                        a = carla.Location(x=float(wx[i]), y=float(wy[i]), z=1.0)
                        b = carla.Location(x=float(wx[i+1]), y=float(wy[i+1]), z=1.0)
                        dbg.draw_line(a, b, thickness=0.012, color=col_line, life_time=0.8)
                    dbg.draw_string(ego_tf.location + carla.Location(z=1.8),
                                    f"{used_mode}", color=col_text, life_time=0.8)
                except Exception:
                    pass

            # === 행동 계획 & 제어 ===
            others = _gather_others(bridge.world, bridge.ego, bridge.map)
            ego_frenet = Vehicle(s=0.0, d=lane_idx * LANE_WIDTH, v=st.v)
            beh = plan_behavior(ego_frenet, lane_idx, others, behavior_cfg)
            lane_idx = int(beh["target_lane"])
            v_ref_beh = float(beh["v_ref"])

            kappa_max = _curvature_from_path(wx, wy)
            v_cap_curve = (preset.a_lat_max / (kappa_max + 1e-3)) ** 0.5
            v_ref = float(min(v_ref_beh, behavior_cfg.v_ref, v_cap_curve))

            # 안전 보조(선택) — 내부 스코어링만
            _idx, _best, _costs = select_best_safe(ego_frenet, lane_idx, others, behavior_cfg, limits)

            cmds = ctrl.step(cfg.fixed_delta, st,
                             np.array(wx), np.array(wy), np.array(hd), v_ref)

            bridge.apply_control(cmds["steer"], cmds["throttle"], cmds["brake"])

            if passive_clock:
                bridge.world.wait_for_tick()
            else:
                bridge.tick()

            if log_every and time.time() >= t_next:
                print(f"[agent:{driving_style}] mode={used_mode} nwx={len(wx)} "
                      f"v={st.v:.2f} v_ref={v_ref:.2f} lane={lane_idx} "
                      f"kappa={kappa_max:.3f} empty_fallback_cnt={empty_local_cnt}")
                t_next = time.time() + log_every

            elapsed = time.time() - loop_t0
            sleep = max(0.0, bridge.cfg.fixed_delta - elapsed)
            if sleep > 0:
                time.sleep(sleep)

    finally:
        bridge.teardown()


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
    p.add_argument("--nav_start", default=None)
    p.add_argument("--nav_goal", default=None)
    p.add_argument("--teleport_to_start", action="store_true")
    p.add_argument("--route_checkpoints", default=None)
    p.add_argument("--no_draw_route", action="store_true")
    p.add_argument("--nav_mode", choices=["corridor", "follow_route"], default="corridor")
    # 디버그 라인/래티스 시각화 플래그 (기본 OFF)
    p.add_argument("--draw_debug_lines", action="store_true")
    p.add_argument("--draw_lattice_debug", action="store_true")
    a = p.parse_args()

    # 사용자가 'x,y' 형태로 주면 'xy:x,y'로 보정
    spawn_spec = a.spawn
    if spawn_spec and (':' not in spawn_spec):
        spawn_spec = f"xy:{spawn_spec}"

    run_agent(seconds=a.seconds, spawn_spec=spawn_spec, host=a.host, port=a.port, town=a.town,
              spectator_follow=a.spectator_follow, log_every=a.log_every,
              driving_style=a.driving_style, passive_clock=a.passive_clock,
              follow_toggle_stdin=a.follow_toggle_stdin,
              nav_start=a.nav_start, nav_goal=a.nav_goal, teleport_to_start=a.teleport_to_start,
              route_checkpoints=a.route_checkpoints,
              draw_route=(not a.no_draw_route), nav_mode=a.nav_mode,
              draw_debug_lines=a.draw_debug_lines,
              draw_lattice_debug=a.draw_lattice_debug)


if __name__ == "__main__":
    main()
