# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import List, Tuple
import math
import numpy as np

try:
    import carla  # type: ignore
except Exception:
    carla = None


def _heading(p0, p1) -> float:
    return float(math.atan2((p1[1] - p0[1]), (p1[0] - p0[0])))

def _dedup_keep_spacing(xy: List[Tuple[float, float]], min_ds: float = 2.0) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    last = None
    for p in xy:
        if last is None:
            out.append(p); last = p; continue
        dx = p[0] - last[0]; dy = p[1] - last[1]
        if (dx*dx + dy*dy) >= (min_ds*min_ds):
            out.append(p); last = p
    if not out and xy:
        out = [xy[0]]
    return out

def _nearest_index(poly: np.ndarray, x: float, y: float) -> int:
    d2 = (poly[:, 0] - x)**2 + (poly[:, 1] - y)**2
    return int(np.argmin(d2))


class RouteNavigator:
    """Build a global polyline route; provide local preview in 'corridor' or 'follow_route'."""
    def __init__(self, world, checkpoints_xy: List[Tuple[float, float]], sampling_resolution: float = 2.0):
        if carla is None:
            raise ImportError("CARLA not installed")
        self.world = world
        self.map = world.get_map()
        self.ds = float(sampling_resolution)
        self._route_xy: List[Tuple[float, float]] = []
        self._build_route(checkpoints_xy)

    @classmethod
    def from_start_goal(cls, world, start_xy: Tuple[float, float], goal_xy: Tuple[float, float],
                        sampling_resolution: float = 2.0):
        return cls(world, [start_xy, goal_xy], sampling_resolution)

    # ---------- public ----------
    def route_len(self) -> int:
        return len(self._route_xy)

    def local_preview(self, x: float, y: float, lookahead_m: float = 90.0,
                      mode: str = "corridor") -> Tuple[List[float], List[float], List[float]]:
        if len(self._route_xy) < 2:
            return [], [], []
        if mode == "follow_route":
            return self._slice_polyline(x, y, lookahead_m)

        # ----- corridor (dynamic route_yaw + lateral offset penalty)
        P = np.asarray(self._route_xy, dtype=float)

        def nearest_and_dir(x0, y0):
            i0 = _nearest_index(P, x0, y0)
            i1 = min(len(P) - 1, i0 + 1)
            return i0, i1, _heading(P[i0], P[i1])

        def dist_to_poly(x0, y0):
            best = 1e9
            for i in range(len(P) - 1):
                ax, ay = P[i]; bx, by = P[i+1]
                vx, vy = bx - ax, by - ay
                wx, wy = x0 - ax, y0 - ay
                vv = vx*vx + vy*vy + 1e-9
                t = max(0.0, min(1.0, (wx*vx + wy*vy) / vv))
                px, py = ax + t*vx, ay + t*vy
                d2 = (px - x0)**2 + (py - y0)**2
                if d2 < best: best = d2
            return math.sqrt(best)

        w = self.map.get_waypoint(
            carla.Location(x=float(x), y=float(y), z=0.0),
            project_to_road=True, lane_type=carla.LaneType.Driving
        )
        if not w:  # offroad
            return [], [], []

        xs, ys, hd = [], [], []
        traveled = 0.0
        while traveled < lookahead_m and w is not None:
            loc = w.transform.location
            xs.append(float(loc.x)); ys.append(float(loc.y))
            yaw = math.radians(w.transform.rotation.yaw)
            hd.append(yaw)

            nxt = w.next(self.ds)
            if not nxt: break

            # update route direction at current loc
            _, _, route_yaw = nearest_and_dir(loc.x, loc.y)

            def score(cw):
                c_loc = cw.transform.location
                cyaw = math.radians(cw.transform.rotation.yaw)
                align = math.cos(cyaw - route_yaw)
                same = 0.2 if (cw.road_id == w.road_id and cw.lane_id == w.lane_id) else 0.0
                off = dist_to_poly(c_loc.x, c_loc.y)
                return align + same - 0.02 * off

            w_next = max(nxt, key=score)

            # reject sharp u-turn
            if len(hd) > 0:
                prev_yaw = hd[-1]
                dyaw = abs(math.atan2(math.sin(math.radians(w_next.transform.rotation.yaw) - prev_yaw),
                                      math.cos(math.radians(w_next.transform.rotation.yaw) - prev_yaw)))
                if dyaw > math.radians(70):
                    break

            w = w_next
            traveled += self.ds

        if len(xs) < 3:
            return [], [], []
        return xs, ys, hd

    def draw_route(self, color: Tuple[int, int, int] = (0, 190, 255), life_time: float = 1.0):
        try:
            dbg = self.world.debug
            pts = self._route_xy
            if len(pts) < 2: return
            col = carla.Color(*color)
            for i in range(len(pts) - 1):
                a = carla.Location(x=float(pts[i][0]), y=float(pts[i][1]), z=1.2)
                b = carla.Location(x=float(pts[i + 1][0]), y=float(pts[i + 1][1]), z=1.2)
                dbg.draw_arrow(a, b, thickness=0.12, arrow_size=0.15, life_time=life_time, color=col)
        except Exception:
            pass

    # ---------- internal ----------
    def _slice_polyline(self, x: float, y: float, lookahead_m: float):
        P = np.asarray(self._route_xy, dtype=float)
        d2 = (P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2
        i0 = int(np.argmin(d2))
        seg = np.diff(P, axis=0)
        seglen = np.linalg.norm(seg, axis=1)
        s = np.concatenate([[0.0], np.cumsum(seglen)])
        s0 = s[i0]; s_target = s0 + float(lookahead_m)
        i1 = int(np.searchsorted(s, s_target))
        i1 = max(i0 + 2, min(i1, len(P) - 1))
        segP = P[i0:i1 + 1]
        wx = segP[:, 0].tolist(); wy = segP[:, 1].tolist()
        dx = np.gradient(segP[:, 0]); dy = np.gradient(segP[:, 1])
        hd = np.arctan2(dy, dx).tolist()
        return wx, wy, hd

    def _build_route(self, checkpoints_xy: List[Tuple[float, float]]):
        route_pts: List[Tuple[float, float]] = []
        if len(checkpoints_xy) < 2:
            self._route_xy = checkpoints_xy[:]; return

        try:
            from agents.navigation.global_route_planner import GlobalRoutePlanner
            from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO
            dao = GlobalRoutePlannerDAO(self.map, self.ds)
            grp = GlobalRoutePlanner(dao); grp.setup()
            for i in range(len(checkpoints_xy) - 1):
                sxy = checkpoints_xy[i]; gxy = checkpoints_xy[i + 1]
                s_loc = carla.Location(x=float(sxy[0]), y=float(sxy[1]), z=0.0)
                g_loc = carla.Location(x=float(gxy[0]), y=float(gxy[1]), z=0.0)
                s_wp = self.map.get_waypoint(s_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                g_wp = self.map.get_waypoint(g_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                if not s_wp or not g_wp: continue
                route = grp.trace_route(s_wp.transform.location, g_wp.transform.location)
                for wp, _ in route:
                    loc = wp.transform.location
                    route_pts.append((float(loc.x), float(loc.y)))
            if len(route_pts) >= 2:
                route_pts = _dedup_keep_spacing(route_pts, min_ds=self.ds)
        except Exception:
            # greedy fallback
            wps: List["carla.Waypoint"] = []
            for xy in checkpoints_xy:
                wp = self.map.get_waypoint(
                    carla.Location(x=float(xy[0]), y=float(xy[1]), z=0.0),
                    project_to_road=True, lane_type=carla.LaneType.Driving
                )
                if wp: wps.append(wp)
            for i in range(len(wps) - 1):
                seg = self._greedy_chain(wps[i], wps[i + 1], ds=self.ds, max_steps=2000)
                for w in seg:
                    loc = w.transform.location
                    route_pts.append((float(loc.x), float(loc.y)))
            if len(route_pts) >= 2:
                route_pts = _dedup_keep_spacing(route_pts, min_ds=self.ds)

        self._route_xy = route_pts if route_pts else _dedup_keep_spacing(checkpoints_xy, min_ds=6.0)

    def _greedy_chain(self, wp_start: "carla.Waypoint", wp_goal: "carla.Waypoint",
                      ds: float = 2.0, max_steps: int = 2000) -> List["carla.Waypoint"]:
        cur = wp_start; res = [cur]
        g = wp_goal.transform.location
        best_d = self._dist_sq(cur.transform.location, g)
        for _ in range(max_steps):
            nxt = cur.next(ds)
            if not nxt: break
            same = [w for w in nxt if w.road_id == cur.road_id and w.lane_id == cur.lane_id]
            cand = same if same else nxt
            def score(w): return -self._dist_sq(w.transform.location, g)
            chosen = max(cand, key=score)
            d = self._dist_sq(chosen.transform.location, g)
            res.append(chosen); cur = chosen
            if d < 9.0: break
            if d >= best_d - 1e-3: break
            best_d = d
        return res

    @staticmethod
    def _dist_sq(a: "carla.Location", b: "carla.Location") -> float:
        dx = float(a.x - b.x); dy = float(a.y - b.y)
        return dx*dx + dy*dy
