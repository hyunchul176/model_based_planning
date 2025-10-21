# -*- coding: utf-8 -*-
"""
Behavior planner 검증용 시나리오 러너 (CARLA 0.9.14)
- Traffic Manager 동기화 + 시드 고정 → 재현성 ↑
- 선행차/블로커 "같은 로드/같은 차선" 스폰 보장 + 최소 거리 확보
- others 검출 안정화 (lane 추정 실패시 skip, s_rel 윈도우)
- 소프트 스타트(초기 v_ref 램프업) + tick 1회 원칙
- 시나리오:
    1) slow_leader_free_left   : 앞차 느리고, 좌측 차선 비어서 LCL 유도
    2) blocked_left_right      : 앞차 느리지만 좌/우 블로커로 차선 변경 억제 → 추종 유도
"""

import argparse
import math
import time
import random
from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np

from integration.carla_bridge import CarlaBridge, BridgeConfig, carla
from control.controller_node import ControllerNode
from behavior.behavior_planner import Vehicle, BehaviorConfig, LANE_WIDTH, plan_behavior
from supervisor.supervisor import select_best_safe, SupervisorLimits


# --------- 도우미: heading/waypoint 추적 ---------
def _heading_from_wp(wp) -> float:
    return math.radians(wp.transform.rotation.yaw)


def _forward_match_waypoint(world_map, ego_tf) -> "carla.Waypoint":
    ego_loc = ego_tf.location
    yaw = math.radians(ego_tf.rotation.yaw)
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    base = world_map.get_waypoint(ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    candidates = [base] if base else []
    if base and base.get_left_lane():
        candidates.append(base.get_left_lane())
    if base and base.get_right_lane():
        candidates.append(base.get_right_lane())
    best, best_dot = base, -1.0
    for wp in candidates:
        if not wp:
            continue
        hd = _heading_from_wp(wp)
        vec = np.array([math.cos(hd), math.sin(hd)])
        d = float(np.dot(fwd, vec))
        if d > best_dot:
            best_dot = d
            best = wp
    return best


def build_centerline_ahead(world_map, ego_tf, lookahead: float = 90.0, ds: float = 2.0,
                           last_lane_id: Optional[int] = None, last_road_id: Optional[int] = None):
    w = _forward_match_waypoint(world_map, ego_tf)
    if w is None:
        return [], [], [], last_lane_id or 0, last_road_id or 0
    # 차선 유지 가중치: 이전 lane/road를 우선적으로 계속 잇기
    if last_lane_id is not None and w.lane_id != last_lane_id:
        for cand in [w, w.get_left_lane() or w, w.get_right_lane() or w]:
            if cand and cand.lane_id == last_lane_id and cand.road_id == (last_road_id or cand.road_id):
                w = cand
                break

    xs, ys, hd = [], [], []
    lane_id, road_id = w.lane_id, w.road_id
    traveled = 0.0
    prev_yaw = _heading_from_wp(w)
    while traveled < lookahead and w is not None:
        xs.append(w.transform.location.x)
        ys.append(w.transform.location.y)
        curr_yaw = _heading_from_wp(w)
        hd.append(curr_yaw)
        # 급격한 yaw 변화를 만나면 중단 (분기/램프 진입 억제)
        dyaw = abs(math.atan2(math.sin(curr_yaw - prev_yaw), math.cos(curr_yaw - prev_yaw)))
        if len(hd) > 1 and dyaw > math.radians(45):
            break
        prev_yaw = curr_yaw

        nxt_list = w.next(ds)
        if not nxt_list:
            break

        # 동일 road/lane 유지 선호
        chosen = None
        same_lane = [c for c in nxt_list if c.road_id == road_id and c.lane_id == lane_id]
        if same_lane:
            chosen = same_lane[0]
        else:
            same_road = [c for c in nxt_list if c.road_id == road_id]
            curr_v = np.array([math.cos(curr_yaw), math.sin(curr_yaw)])
            pool = same_road if same_road else nxt_list
            dots = [float(np.dot(curr_v, np.array([math.cos(_heading_from_wp(c)), math.sin(_heading_from_wp(c))]))) for c in pool]
            chosen = pool[int(np.argmax(dots))]

        cand_yaw = _heading_from_wp(chosen)
        if abs(math.atan2(math.sin(cand_yaw - curr_yaw), math.cos(cand_yaw - curr_yaw))) > math.radians(60):
            break

        traveled += ds
        w = chosen
        # lane/road 유지
        if w.lane_id == lane_id and w.road_id == road_id:
            lane_id = w.lane_id
            road_id = w.road_id

    return xs, ys, hd, lane_id, road_id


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


# --------- others(주변차) 안정 검출 ---------
def _estimate_lane_and_sd(world_map, ego_tf, other_tf) -> Optional[Tuple[float, float, int]]:
    ex, ey = ego_tf.location.x, ego_tf.location.y
    ox, oy = other_tf.location.x, other_tf.location.y
    yaw = math.radians(ego_tf.rotation.yaw)
    dx, dy = ox - ex, oy - ey
    s_rel = dx * math.cos(yaw) + dy * math.sin(yaw)

    ego_wp = world_map.get_waypoint(ego_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    oth_wp = world_map.get_waypoint(other_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if not ego_wp or not oth_wp:
        return None
    # 같은 섹션/로드가 아니면 차선 비교 신뢰도↓ → skip
    if (ego_wp.road_id != oth_wp.road_id) or (ego_wp.section_id != oth_wp.section_id):
        return None

    lane_delta = oth_wp.lane_id - ego_wp.lane_id
    lane_delta = int(max(-1, min(1, lane_delta)))  # -1/0/+1
    lane_idx = 1 + lane_delta  # 0/1/2
    d_abs = lane_idx * LANE_WIDTH
    return s_rel, d_abs, lane_idx


def _gather_others(world, ego_actor, world_map, radius: float = 150.0) -> List[Vehicle]:
    others: List[Vehicle] = []
    ego_tf = ego_actor.get_transform()
    actors = world.get_actors().filter("vehicle.*")
    for a in actors:
        if a.id == ego_actor.id:
            continue
        if a.get_location().distance(ego_tf.location) > radius:
            continue
        info = _estimate_lane_and_sd(world_map, ego_tf, a.get_transform())
        if info is None:
            continue
        s_rel, d_abs, _ = info
        # s_rel: -80m ~ +150m 범위만 (너무 멀거나 비정상 값 컷)
        if not (-80.0 <= s_rel <= 150.0):
            continue
        vel = a.get_velocity()
        v = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
        others.append(Vehicle(s=s_rel, d=d_abs, v=v))
    return others


# --------- Traffic Manager 세팅 ---------
def _setup_tm(client, tm_port: int):
    tm = client.get_trafficmanager(tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(42)
    tm.global_percentage_speed_difference(0)  # TM 차량 속도 차이 0%
    tm.set_respawn_dormant_vehicles(False)
    return tm


# --------- 스폰 유틸 ---------
def _spawn_vehicle(world, lib, blueprint_filter: str, transform, autopilot: bool, tm_port: int):
    bps = lib.filter(blueprint_filter) or lib.filter("vehicle.*")
    bp = bps[0]
    tf = carla.Transform(transform.location, transform.rotation)
    tf.location.z += 0.5
    actor = world.try_spawn_actor(bp, tf)
    if actor and autopilot:
        actor.set_autopilot(True, tm_port)
    return actor


def _spawn_same_lane_ahead(bridge: CarlaBridge, dist_min: float, dist_max: float,
                           desired_speed: float) -> Optional["carla.Actor"]:
    """
    ego 기준 같은 road/lane으로 dist_min~dist_max 사이 지점 후보를 훑어 spawn.
    너무 가까우면 파괴하고 재시도. spawn 실패 시 None.
    """
    ego = bridge.ego
    ego_loc = ego.get_transform().location
    ego_wp = bridge.map.get_waypoint(ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if not ego_wp:
        return None
    road_id = ego_wp.road_id
    lane_id = ego_wp.lane_id
    lib = bridge.world.get_blueprint_library()

    # 여러 거리 후보 시도 (재현성 위해 시드 고정)
    random.seed(42)
    distances = list(np.arange(dist_min, dist_max + 1e-6, 5.0))
    for d in distances:
        cand = ego_wp.next(d)
        if not cand:
            continue
        same_lane = [w for w in cand if w.road_id == road_id and w.lane_id == lane_id]
        w = same_lane[0] if same_lane else cand[0]
        # ego와 최소 40m 이상 떨어진 케이스만 허용
        if w.transform.location.distance(ego_loc) < 40.0:
            continue
        actor = _spawn_vehicle(bridge.world, lib, "vehicle.*model3", w.transform, autopilot=False, tm_port=bridge.cfg.tm_port)
        if actor:
            tf = actor.get_transform()
            yaw = math.radians(tf.rotation.yaw)
            actor.set_target_velocity(carla.Vector3D(desired_speed * math.cos(yaw),
                                                     desired_speed * math.sin(yaw), 0.0))
            return actor
    return None


def _spawn_blocker_adjacent(bridge: CarlaBridge, lane_offset: int, s_back: float, speed: float) -> Optional["carla.Actor"]:
    """
    ego 기준 바로 옆 차선(lane_offset=-1:우, +1:좌)에 s_back m 뒤쪽에 블로커 스폰.
    """
    ego = bridge.ego
    ego_tf = ego.get_transform()
    ego_wp = bridge.map.get_waypoint(ego_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if not ego_wp:
        return None
    if lane_offset == +1:
        target_lane_wp = ego_wp.get_left_lane()
    elif lane_offset == -1:
        target_lane_wp = ego_wp.get_right_lane()
    else:
        return None
    if not target_lane_wp:
        return None

    # 뒤쪽 s_back만큼 previous로 이동
    prev_list = target_lane_wp.previous(max(5.0, s_back))
    if not prev_list:
        return None
    w = prev_list[0]
    # 스폰
    lib = bridge.world.get_blueprint_library()
    actor = _spawn_vehicle(bridge.world, lib, "vehicle.*", w.transform, autopilot=False, tm_port=bridge.cfg.tm_port)
    if actor:
        tf = actor.get_transform()
        yaw = math.radians(tf.rotation.yaw)
        actor.set_target_velocity(carla.Vector3D(speed * math.cos(yaw),
                                                 speed * math.sin(yaw), 0.0))
    return actor


# --------- 시나리오 정의 ---------
@dataclass
class ScenarioConfig:
    name: str
    town: Optional[str] = None
    seconds: float = 45.0


class ScenarioRunner:
    def __init__(self, cfg: BridgeConfig):
        if carla is None:
            raise ImportError("CARLA not available")
        self.bridge = CarlaBridge(cfg)
        self.tm = None

    def run(self, sc: ScenarioConfig, spectator_follow: bool = True, log_every: float = 1.0):
        self.bridge.connect()
        self.tm = _setup_tm(self.bridge.client, self.bridge.cfg.tm_port)
        try:
            self.bridge.ensure_ego()
            if spectator_follow:
                try:
                    self.bridge.set_spectator_follow(True)
                except Exception:
                    pass

            ctrl = ControllerNode()
            behavior_cfg = BehaviorConfig()
            limits = SupervisorLimits()

            # 시나리오 초기 스폰
            leader = None
            blockers = []

            if sc.name == "slow_leader_free_left":
                # 같은 차선 55~85m 전방에 느린 선행차 → 좌측 차선은 비워둠
                leader = _spawn_same_lane_ahead(self.bridge, dist_min=55.0, dist_max=85.0, desired_speed=7.0)

            elif sc.name == "blocked_left_right":
                # 앞에 느린 선행차 + 좌/우 뒤쪽에 블로커 → 차선 변경 억제, 추종 유도
                leader = _spawn_same_lane_ahead(self.bridge, dist_min=45.0, dist_max=75.0, desired_speed=8.0)
                # 좌/우 차선에 8~12m 뒤쪽 블로커
                bL = _spawn_blocker_adjacent(self.bridge, lane_offset=+1, s_back=10.0, speed=11.0)
                bR = _spawn_blocker_adjacent(self.bridge, lane_offset=-1, s_back=10.0, speed=11.0)
                blockers = [a for a in [bL, bR] if a is not None]

            t_start = time.time()
            t_end = t_start + sc.seconds
            last_lane_id = None
            last_road_id = None
            lane_idx = 1
            t_next_log = 0.0

            while time.time() < t_end:
                # ---- 루프 시작 (tick은 루프당 1회: 아래 apply_control 이후) ----
                st = self.bridge.get_state()
                ego_tf = self.bridge.ego.get_transform()

                # 센터라인 생성
                wx, wy, hd, last_lane_id, last_road_id = build_centerline_ahead(
                    self.bridge.map, ego_tf, lookahead=90.0, ds=2.0,
                    last_lane_id=last_lane_id, last_road_id=last_road_id
                )
                if len(wx) < 3:
                    # fallback: 직선 lookahead
                    fwd = np.array([math.cos(st.yaw), math.sin(st.yaw)])
                    base = np.array([st.x, st.y])
                    pts = [base + i * 2.0 * fwd for i in range(1, 41)]
                    wx = [p[0] for p in pts]
                    wy = [p[1] for p in pts]
                    hd = [st.yaw for _ in wx]

                # 주변차 수집(안정 필터 포함)
                others = _gather_others(self.bridge.world, self.bridge.ego, self.bridge.map, radius=150.0)

                # 행동 계획 (IDM/MOBIL)
                ego_frenet = Vehicle(s=0.0, d=lane_idx * LANE_WIDTH, v=st.v)
                beh = plan_behavior(ego_frenet, lane_idx, others, behavior_cfg)
                target_lane = int(beh["target_lane"])
                v_ref_beh = float(beh["v_ref"])

                # 곡률 기반 속도 상한
                kappa_max = _curvature_from_path(wx, wy)
                a_lat_max = 2.5
                v_cap_curve = (a_lat_max / (kappa_max + 1e-3)) ** 0.5

                # 소프트 스타트 (초반 3초 ramp)
                ramp = min(1.0, (time.time() - t_start) / 3.0)
                v_ref = float(min(v_ref_beh, behavior_cfg.v_ref, v_cap_curve) * ramp)

                lane_idx = target_lane

                # (옵션) Supervisor 훅 - 현재 코드는 placeholder
                _idx, _best, _costs = select_best_safe(ego_frenet, lane_idx, others, behavior_cfg, limits)

                # 제어
                cmds = ctrl.step(self.bridge.cfg.fixed_delta, st,
                                 np.array(wx), np.array(wy), np.array(hd), v_ref)

                # 안전 제동 오버라이드 (gap/ttc)
                lane_center_d = lane_idx * LANE_WIDTH
                leader_local = None
                best_s = float("inf")
                for o in others:
                    if abs(o.d - lane_center_d) <= 0.75 * LANE_WIDTH and 0.0 < o.s < best_s:
                        best_s = o.s
                        leader_local = o
                if leader_local is not None:
                    gap = best_s
                    rel = st.v - leader_local.v
                    ttc = gap / max(rel, 1e-3) if rel > 0 else float("inf")
                    if gap < 10.0 or ttc < 1.5:
                        danger = max(0.0, (10.0 - gap) / 10.0)
                        hard = max(0.6, danger, 0.6 if ttc < 1.5 else 0.0)
                        cmds["throttle"] = 0.0
                        cmds["brake"] = max(cmds["brake"], min(1.0, hard))

                # 제어 적용 후 tick (루프당 정확히 1회)
                # self.bridge.apply_control(cmds["steer"], cmds["throttle"], cmds["brake"])
                # self.bridge.tick()
                 # 제어 적용
                self.bridge.apply_control(cmds["steer"], cmds["throttle"], cmds["brake"])

                # (NEW) 스펙테이터가 매 프레임 ego를 따라오도록 갱신
                try:
                    self.bridge.update_spectator_follow()
                except Exception:
                    pass

                # 루프당 정확히 1회 tick
                self.bridge.tick()

                # 로그
                if log_every and time.time() >= t_next_log:
                    print(f"[scenario:{sc.name}] v={st.v:.2f} v_ref={v_ref:.2f} target_lane={target_lane} "
                          f"others={len(others)} kappa={kappa_max:.3f}")
                    t_next_log = time.time() + log_every

            print(f"[scenario_runner] Completed scenario: {sc.name}")

        finally:
            self.bridge.teardown()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, choices=["slow_leader_free_left", "blocked_left_right"])
    p.add_argument("--town", default=None)
    p.add_argument("--seconds", type=float, default=45.0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    args = p.parse_args()

    cfg = BridgeConfig(host=args.host, port=args.port, town=args.town)
    runner = ScenarioRunner(cfg)
    runner.run(ScenarioConfig(name=args.name, town=args.town, seconds=args.seconds))
    

if __name__ == "__main__":
    main()
