# -*- coding: utf-8 -*-
"""
Surrounding vehicles (ALL controlled by OUR stack from the beginning) + Global Route Navigation
- Spawn N vehicles around a chosen origin (ego or spectator), or take over existing ones
- One shared RouteNavigator (from --nav_start/--nav_goal or --route_checkpoints)
- Each tick, every agent pulls a local preview (corridor or follow_route) around its position
  -> Fallback: map-follow waypoint chain -> straight segment
- All vehicles use OUR stack (IDM/MOBIL + planners + controllers) from t=0
- After --switch_after seconds (default 20): switch ALL to AGGRESSIVE style
- One synchronous loop: compute controls for all, apply all, then world.tick() once
- Debug markers: ONLY a very dark/transparent line and a small label text (NO arrows/boxes)
"""

from __future__ import annotations
import argparse
import math
import time
import random
import json
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import numpy as np

from integration.carla_bridge import CarlaBridge, BridgeConfig, carla
from integration.navigation import RouteNavigator
from control.controller_node import ControllerNode
from behavior.behavior_planner import Vehicle, BehaviorConfig, LANE_WIDTH, plan_behavior
from behavior.behavior_presets import get_preset, apply_cost_weights


# ---------------- waypoint/geometry utils ----------------
def _heading_from_wp(wp) -> float:
    return math.radians(wp.transform.rotation.yaw)

def _forward_match_waypoint(world_map, tf) -> "carla.Waypoint":
    return world_map.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)

def _shift_to_target_lane(start_wp: "carla.Waypoint", delta_lane: int) -> "carla.Waypoint":
    wp = start_wp
    for _ in range(abs(int(delta_lane))):
        wp_next = wp.get_left_lane() if delta_lane > 0 else wp.get_right_lane()
        if not wp_next or wp_next.lane_type != carla.LaneType.Driving:
            return wp
        wp = wp_next
    return wp

def build_centerline_ahead_on_lane(
    world_map, start_tf, force_lane_delta: int = 0, lookahead: float = 80.0, ds: float = 2.0
) -> Tuple[List[float], List[float], List[float]]:
    base = _forward_match_waypoint(world_map, start_tf)
    if base is None:
        return [], [], []
    if force_lane_delta != 0:
        base = _shift_to_target_lane(base, force_lane_delta)

    xs, ys, hd = [], [], []
    w = base
    traveled = 0.0
    prev_yaw = _heading_from_wp(w)
    while traveled < lookahead and w is not None:
        xs.append(w.transform.location.x)
        ys.append(w.transform.location.y)
        curr_yaw = _heading_from_wp(w)
        hd.append(curr_yaw)

        dyaw = abs(math.atan2(math.sin(curr_yaw - prev_yaw), math.cos(curr_yaw - prev_yaw)))
        if len(hd) > 1 and dyaw > math.radians(60):
            break
        prev_yaw = curr_yaw

        nxt = w.next(ds)
        if not nxt:
            break

        same = [c for c in nxt if c.road_id == w.road_id and c.lane_id == w.lane_id]
        chosen = same[0] if same else nxt[0]
        traveled += ds
        w = chosen

    return xs, ys, hd

def _curvature_from_path(xs, ys) -> float:
    x = np.asarray(xs, dtype=float); y = np.asarray(ys, dtype=float)
    if x.size < 3: return 0.0
    dx = np.gradient(x); dy = np.gradient(y); ddx = np.gradient(dx); ddy = np.gradient(dy)
    denom = (dx*dx + dy*dy)**1.5 + 1e-6
    k = np.abs(dx*ddy - dy*ddx)/denom
    k = np.nan_to_num(k, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.max(k))

def _speed(vec: carla.Vector3D) -> float:
    return (vec.x*vec.x + vec.y*vec.y + vec.z*vec.z) ** 0.5


# ---------------- agent state ----------------
@dataclass
class AgentState:
    actor: carla.Actor
    ctrl: ControllerNode
    lane_idx: int             # 0=right, 1=center, 2=left
    behavior: BehaviorConfig  # structure only


class SurroundingAgentsRunner:
    def __init__(
        self,
        cfg: BridgeConfig,
        num_spawn: int = 6,
        control_existing: bool = False,
        spectator_follow_ego: bool = False,
        spawn_origin: str = "ego",
        switch_after: float = 20.0,
        debug_mark: bool = True,
        # nav
        nav_start: Optional[str] = None,
        nav_goal: Optional[str] = None,
        route_checkpoints: Optional[str] = None,
        nav_mode: str = "corridor",
        draw_route: bool = True,
    ):
        self.bridge = CarlaBridge(cfg)
        self.num_spawn = num_spawn
        self.control_existing = control_existing
        self._spectator_follow_ego = spectator_follow_ego
        self._spawn_origin = spawn_origin  # "ego" or "spectator"
        self._switch_after = float(switch_after)
        self._debug_mark = debug_mark

        # driving styles
        self._style_name = "normal"
        self._style_preset = get_preset(self._style_name)
        self._preset_aggr = get_preset("aggressive")

        # route navigation (shared)
        self._nav_mode = nav_mode
        self._draw_route = draw_route
        self._navigator: RouteNavigator | None = None
        self._nav_start_arg = nav_start
        self._nav_goal_arg = nav_goal
        self._route_checkpoints_arg = route_checkpoints

        self.agents: List[AgentState] = []
        self._t_start = 0.0
        self._switched = False

    # ----------- route helpers -----------
    @staticmethod
    def _parse_xy(s: str) -> Tuple[float, float]:
        if "," in s:
            x, y = s.split(",", 1)
        else:
            x, y = s.split()
        return float(x), float(y)

    def _init_navigator_if_any(self):
        try:
            if self._route_checkpoints_arg:
                with open(self._route_checkpoints_arg, "r") as f:
                    data = json.load(f)
                if "checkpoints" in data:
                    cps = [(float(x), float(y)) for x, y in data["checkpoints"]]
                else:
                    pts = data.get("points", [])
                    cps = [(float(x), float(y)) for x, y, *_ in pts]
                if cps and len(cps) >= 2:
                    self._navigator = RouteNavigator(self.bridge.world, cps, sampling_resolution=2.0)
            elif self._nav_start_arg and self._nav_goal_arg:
                s_xy = self._parse_xy(self._nav_start_arg)
                g_xy = self._parse_xy(self._nav_goal_arg)
                self._navigator = RouteNavigator.from_start_goal(self.bridge.world, s_xy, g_xy, sampling_resolution=2.0)

            if self._navigator:
                print(f"[surrounding] global route points = {self._navigator.route_len()}")
                if self._draw_route:
                    # very dark & transparent route line
                    try:
                        self._navigator.draw_route(life_time=0.5, color=carla.Color(10, 40, 15, 40))
                    except TypeError:
                        self._navigator.draw_route(life_time=0.5, color=carla.Color(10, 40, 15))
                if self._navigator.route_len() < 2:
                    print("[surrounding][WARN] route too short; will rely on map-follow fallback.")
        except Exception as e:
            print(f"[surrounding][WARN] navigator init failed: {e}")
            self._navigator = None

    # ----------- spawn helpers -----------
    def _spawn_near_origin(self, delta_lane: int, s_offset: float) -> Optional[carla.Actor]:
        """
        delta_lane: +1 left, -1 right, 0 same
        s_offset: >0 ahead, <0 behind
        """
        base_tf = (
            self.bridge.spectator.get_transform()
            if self._spawn_origin == "spectator"
            else self.bridge.ego.get_transform()
        )
        base_wp = self.bridge.map.get_waypoint(base_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if not base_wp:
            return None
        lane_wp = _shift_to_target_lane(base_wp, delta_lane)

        dist = max(5.0, abs(float(s_offset)))
        cand = None
        if s_offset >= 0:
            nxt = lane_wp.next(dist)
            if nxt:
                cand = nxt[0]
        else:
            prv = lane_wp.previous(dist)
            if prv:
                cand = prv[0]
        if cand is None:
            return None

        tf = carla.Transform(cand.transform.location, cand.transform.rotation)
        tf.location.z = max(tf.location.z + 1.2, cand.transform.location.z + 1.2)

        lib = self.bridge.world.get_blueprint_library()
        bp_list = lib.filter("vehicle.*")
        bp = lib.filter("vehicle.audi.tt")[0] if lib.filter("vehicle.audi.tt") else bp_list[0]
        actor = self.bridge.world.try_spawn_actor(bp, tf)
        if actor:
            actor.set_autopilot(False)  # TM 사용 안 함
        return actor

    def _take_over_existing(self, max_n: int) -> List[carla.Actor]:
        actors = self.bridge.world.get_actors().filter("vehicle.*")
        res = []
        for a in actors:
            if a.id == self.bridge.ego.id:
                continue
            a.set_autopilot(False)
            res.append(a)
            if len(res) >= max_n:
                break
        return res

    # -------------- init --------------
    def setup(self):
        # 시작 스타일(NORMAL) cost 가중치 반영
        apply_cost_weights(self._style_preset.cost_weights)

        self.bridge.connect()
        self.bridge.ensure_ego()

        # spectator follow 기본 OFF. 시작시에만 에고 뒤쪽으로 스냅
        if self._spectator_follow_ego:
            try:
                self.bridge.set_spectator_follow(True)
            except Exception:
                pass
        else:
            try:
                tf = self.bridge.ego.get_transform()
                yaw = tf.rotation.yaw
                back = 12.0; up = 6.0
                tx = tf.location.x - back * math.cos(math.radians(yaw))
                ty = tf.location.y - back * math.sin(math.radians(yaw))
                loc = carla.Location(tx, ty, tf.location.z + up)
                rot = carla.Rotation(pitch=-15.0, yaw=yaw)
                self.bridge.spectator.set_transform(carla.Transform(loc, rot))
            except Exception:
                pass

        random.seed(42)

        if self.control_existing:
            controlled = self._take_over_existing(self.num_spawn)
        else:
            # spawn around origin (ego or spectator)
            deltas = [0, +1, -1, 0, +1, -1]
            offsets = [40.0, 55.0, 55.0, -20.0, -35.0, -35.0]
            controlled = []
            for i in range(self.num_spawn):
                actor = self._spawn_near_origin(
                    delta_lane=deltas[i % len(deltas)],
                    s_offset=offsets[i % len(offsets)],
                )
                if actor:
                    controlled.append(actor)
                time.sleep(0.02)

        print(f"[surrounding] spawned={len(controlled)} (OUR STACK from start, style=NORMAL)")
        for a in controlled:
            self.agents.append(AgentState(actor=a, ctrl=ControllerNode(), lane_idx=1, behavior=BehaviorConfig()))

        # init navigator once
        self._init_navigator_if_any()

        self._t_start = time.time()
        self._switched = False

    # ---- per-tick control for all agents ----
    def _local_path_for_agent(self, tf, lane_idx: int) -> Tuple[List[float], List[float], List[float], str]:
        """Return (wx, wy, hd, used_mode). Robust construction with fallbacks."""
        wx: List[float] = []; wy: List[float] = []; hd: List[float] = []
        used_mode = "none"

        if self._navigator is not None:
            # Use navigator local preview around agent pose
            x = float(tf.location.x); y = float(tf.location.y)
            wx, wy, hd = self._navigator.local_preview(x, y, lookahead_m=80.0, mode=self._nav_mode)
            used_mode = f"nav:{self._nav_mode}"

        if len(wx) < 3:
            # map-follow on target lane
            wx, wy, hd = build_centerline_ahead_on_lane(
                self.bridge.map, tf, force_lane_delta=(lane_idx - 1), lookahead=80.0, ds=2.0
            )
            used_mode = "map-follow"

        if len(wx) < 3:
            # straight fallback
            yaw = math.radians(tf.rotation.yaw)
            fwd = np.array([math.cos(yaw), math.sin(yaw)])
            base = np.array([tf.location.x, tf.location.y])
            pts = [base + i * 2.0 * fwd for i in range(1, 41)]
            wx = [p[0] for p in pts]; wy = [p[1] for p in pts]; hd = [yaw for _ in wx]
            used_mode = "straight-fallback"

        return wx, wy, hd, used_mode

    def _step_all_stack(self):
        world_map = self.bridge.map
        all_actors = self.bridge.world.get_actors().filter("vehicle.*")
        preset = self._style_preset

        cmds: Dict[int, Tuple[float, float, float]] = {}

        for ag in self.agents:
            tf = ag.actor.get_transform()
            yaw = math.radians(tf.rotation.yaw)
            v = _speed(ag.actor.get_velocity())

            # others (in agent frame)
            others: List[Vehicle] = []
            ex, ey = tf.location.x, tf.location.y
            for a in all_actors:
                if a.id == ag.actor.id: continue
                loc = a.get_transform().location
                if loc.distance(tf.location) > 120.0: continue
                dx, dy = loc.x - ex, loc.y - ey
                s_rel = dx * math.cos(yaw) + dy * math.sin(yaw)

                ag_wp = world_map.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
                oth_wp = world_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                if not ag_wp or not oth_wp or ag_wp.road_id != oth_wp.road_id or ag_wp.section_id != oth_wp.section_id:
                    continue
                lane_delta = max(-1, min(1, oth_wp.lane_id - ag_wp.lane_id))
                lane_idx_o = 1 + lane_delta
                d_abs = lane_idx_o * LANE_WIDTH
                ov = _speed(a.get_velocity())
                if -80.0 <= s_rel <= 150.0:
                    others.append(Vehicle(s=s_rel, d=d_abs, v=ov))

            # behavior + lane target
            ego_frenet = Vehicle(s=0.0, d=ag.lane_idx * LANE_WIDTH, v=v)
            beh = plan_behavior(ego_frenet, ag.lane_idx, others, preset.behavior_cfg)
            target_lane = int(beh["target_lane"])
            v_ref_beh = float(beh["v_ref"])
            ag.lane_idx = target_lane

            # path (navigator first)
            wx, wy, hd, used_mode = self._local_path_for_agent(tf, ag.lane_idx)

            # curvature-limited speed cap
            kappa_max = _curvature_from_path(wx, wy)
            v_cap_curve = (preset.a_lat_max / (kappa_max + 1e-3)) ** 0.5
            v_ref = float(min(v_ref_beh, preset.behavior_cfg.v_ref, v_cap_curve))

            # control
            st_like = type("S", (), dict(x=tf.location.x, y=tf.location.y, yaw=yaw, v=v))()
            cmd = ag.ctrl.step(self.bridge.cfg.fixed_delta, st_like,
                               np.array(wx), np.array(wy), np.array(hd), v_ref)
            cmds[ag.actor.id] = (float(cmd["steer"]), float(cmd["throttle"]), float(cmd["brake"]))

            # ultra dark/transparent per-agent debug line + tiny label (NO arrows/boxes)
            try:
                dbg = self.bridge.world.debug
                try:
                    col_line = carla.Color(5, 30, 10, 30)   # very dark + highly transparent
                    col_text = carla.Color(15, 60, 25, 40)  # still dark, a bit more visible
                except TypeError:
                    col_line = carla.Color(5, 30, 10)
                    col_text = carla.Color(15, 60, 25)
                for i in range(len(wx) - 1):
                    a = carla.Location(x=float(wx[i]), y=float(wy[i]), z=1.0)
                    b = carla.Location(x=float(wx[i+1]), y=float(wy[i+1]), z=1.0)
                    dbg.draw_line(a, b, thickness=0.03, color=col_line, life_time=0.20)
                dbg.draw_string(tf.location + carla.Location(z=1.8),
                                f"{used_mode}", color=col_text, life_time=0.20)
            except Exception:
                pass

        # apply all controls (single tick occurs in run)
        for ag in self.agents:
            s, t, b = cmds.get(ag.actor.id, (0.0, 0.0, 0.0))
            ag.actor.apply_control(carla.VehicleControl(steer=s, throttle=t, brake=b))

    # -------------- style switch --------------
    def _maybe_switch_style_to_aggressive(self):
        if self._switched:
            return
        if (time.time() - self._t_start) < self._switch_after:
            return
        print(f"[switch] Switching ALL surrounding vehicles to AGGRESSIVE style at t={self._switch_after:.1f}s")
        self._style_name = "aggressive"
        self._style_preset = self._preset_aggr
        apply_cost_weights(self._style_preset.cost_weights)
        self._switched = True

    # -------------- debug draw (text only) --------------
    def _draw_debug(self):
        if not self._debug_mark:
            return
        try:
            dbg = self.bridge.world.debug
            try:
                col = carla.Color(12, 50, 20, 40)
            except TypeError:
                col = carla.Color(12, 50, 20)
            for ag in self.agents:
                tf = ag.actor.get_transform()
                v = _speed(ag.actor.get_velocity())
                lbl = f"id={ag.actor.id} {self._style_name} v={v:.1f}"
                dbg.draw_string(tf.location + carla.Location(z=2.2), lbl, life_time=0.20, color=col)
        except Exception:
            pass

    # -------------- main loop --------------
    def run(self, seconds: float = 60.0, spectator_follow_ego: bool = False, log_every: float = 1.0, passive_clock: bool = False):
        self.setup()
        t_end = None if seconds is not None and float(seconds) < 0 else (self._t_start + float(seconds))
        next_log = 0.0

        try:
            while True:
                loop_t0 = time.time()
                if t_end is not None and time.time() >= t_end:
                    print("[surrounding] finished")
                    break

                self._maybe_switch_style_to_aggressive()

                if spectator_follow_ego:
                    try: self.bridge.update_spectator_follow()
                    except Exception: pass

                self._step_all_stack()
                if passive_clock: self.bridge.world.wait_for_tick()
                else:             self.bridge.tick()

                # pace to real-time
                elapsed = time.time() - loop_t0
                sleep = max(0.0, self.bridge.cfg.fixed_delta - elapsed)
                if sleep > 0: time.sleep(sleep)

                self._draw_debug()

                if log_every and time.time() >= next_log:
                    try:
                        sim_t = self.bridge.world.get_snapshot().timestamp.elapsed_seconds
                        print(f"[surrounding] sim_t={sim_t:6.2f} total={len(self.agents)} style={self._style_name} nav={'on' if self._navigator else 'off'}")
                    except Exception:
                        print(f"[surrounding] total={len(self.agents)} style={self._style_name} nav={'on' if self._navigator else 'off'}")
                    next_log = time.time() + log_every

        finally:
            self.bridge.teardown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default=None)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--num_spawn", type=int, default=6)
    ap.add_argument("--use_existing", action="store_true", help="take over existing vehicles instead of spawning")
    ap.add_argument("--spectator_follow", action="store_true")
    ap.add_argument("--spawn_origin", choices=["ego", "spectator"], default="ego")
    ap.add_argument("--switch_after", type=float, default=20.0)
    ap.add_argument("--no_debug_mark", action="store_true")
    ap.add_argument("--passive_clock", action="store_true", help="Do NOT call world.tick(); wait_for_tick() only.")
    # navigation
    ap.add_argument("--nav_start", default=None, help='start "x,y" or "x y"')
    ap.add_argument("--nav_goal",  default=None, help='goal  "x,y" or "x y"')
    ap.add_argument("--route_checkpoints", default=None, help="json with {'checkpoints': [[x,y],...]} or {'points': [[x,y],...]}")
    ap.add_argument("--nav_mode", choices=["corridor","follow_route"], default="corridor")
    ap.add_argument("--no_draw_route", action="store_true")
    args = ap.parse_args()

    cfg = BridgeConfig(host=args.host, port=args.port, town=args.town)

    runner = SurroundingAgentsRunner(
        cfg,
        num_spawn=args.num_spawn,
        control_existing=args.use_existing,
        spectator_follow_ego=args.spectator_follow,
        spawn_origin=args.spawn_origin,
        switch_after=args.switch_after,
        debug_mark=(not args.no_debug_mark),
        nav_start=args.nav_start,
        nav_goal=args.nav_goal,
        route_checkpoints=args.route_checkpoints,
        nav_mode=args.nav_mode,
        draw_route=(not args.no_draw_route),
    )
    runner.run(seconds=args.seconds, spectator_follow_ego=args.spectator_follow,
               log_every=1.0, passive_clock=args.passive_clock)


if __name__ == "__main__":
    main()
