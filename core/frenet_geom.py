
from __future__ import annotations
from typing import Dict, List, Tuple
import math

def build_ref_centerline_ahead(world, ego_transform, horizon_m: float = 60.0, ds: float = 0.5) -> Dict[str, List[float]]:
    import carla
    mp: 'carla.Map' = world.get_map()
    ego_loc = ego_transform.location
    ego_wp = mp.get_waypoint(ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)

    pts = []
    dist = 0.0
    wp = ego_wp
    pts.append(wp.transform)
    while dist < horizon_m:
        nxt = wp.next(ds)
        if not nxt:
            break
        wp = nxt[0]
        if wp.lane_id != ego_wp.lane_id or wp.road_id != ego_wp.road_id:
            # 같은 차선만 따른다 (행동계획에서 차선 변경 결정)
            break
        pts.append(wp.transform)
        dist += ds

    xs, ys, yaws = [], [], []
    for tf in pts:
        xs.append(tf.location.x)
        ys.append(tf.location.y)
        # CARLA의 yaw는 degree, 시계방향(Clockwise). 라디안으로 변환 후 시계 기준 유지.
        yaw_deg = tf.rotation.yaw
        yaw = math.radians(yaw_deg)
        yaws.append(yaw)
    # s 누적
    ss = [0.0]
    for i in range(1, len(xs)):
        dx = xs[i]-xs[i-1]; dy = ys[i]-ys[i-1]
        ss.append(ss[-1] + math.hypot(dx, dy))
    return { "s": ss, "x": xs, "y": ys, "yaw": yaws }

def _heading_unit_from_carla_yaw(yaw_rad: float) -> Tuple[float, float]:
    # CARLA: yaw 증가가 시계방향. 표준 삼각함수는 반시계 기준이므로 sin 부호를 반대로.
    # 진행 방향 단위벡터 t = [cos(yaw), -sin(yaw)]
    return (math.cos(yaw_rad), -math.sin(yaw_rad))

def _left_normal_from_heading(tx: float, ty: float) -> Tuple[float, float]:
    # 왼쪽 법선 n_left = rotate_ccw(t, +90deg) in clock-wise convention => [sin, cos]
    return (ty, -tx)  # 유도: t=[cos,-sin]이면 n_left=[-(-sin), -cos] = [sin, -cos] ... 재검증 필요
    # 하지만 위 표현은 실수 위험. 보다 명확하게 다시 정의:
    # t=[cos, -sin]; 왼쪽은 차량 좌측(운전석 쪽). 오른쪽 벡터 r = [ -ty, tx ]
    # 따라서 왼쪽 벡터 n_left = -r = [ ty, -tx ]

def sd_to_xy(ref: dict, s: float, d: float):
    """
    ref centerline의 arc-length s에서 좌측으로 d 오프셋한 (x,y)와 yaw(rad)를 반환.
    """
    import math

    ss = ref["s"]; xs = ref["x"]; ys = ref["y"]; yaws = ref["yaw"]

    # s 구간 탐색 (선형보간)
    if s <= ss[0]:
        i = 0
    elif s >= ss[-1]:
        i = len(ss) - 2
    else:
        lo, hi = 0, len(ss) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if ss[mid] <= s: lo = mid
            else:            hi = mid
        i = lo

    s0, s1 = ss[i], ss[i+1]
    u = 0.0 if s1 == s0 else (s - s0) / (s1 - s0)

    x_ref = xs[i]   + u * (xs[i+1]   - xs[i])
    y_ref = ys[i]   + u * (ys[i+1]   - ys[i])
    yaw   = yaws[i] + u * (yaws[i+1] - yaws[i])

    # 전방/좌측 단위벡터
    tx, ty = math.cos(yaw), math.sin(yaw)    # forward
    # ★ 왼쪽 법선 부호 교정: 이전에 [-sin, +cos]였다면, 오른쪽으로 나가므로 반대로 바꿉니다.
    nx, ny = +math.sin(yaw), -math.cos(yaw)  # left normal (교정)

    return x_ref + d * nx, y_ref + d * ny, yaw

def project_xy_to_ref_s(ref: Dict[str, List[float]], x: float, y: float) -> float:
    """ (x,y)를 ref polyline에 정사영해 가장 가까운 arc-length s를 반환 """
    ss = ref["s"]; xs = ref["x"]; ys = ref["y"]
    best_s = ss[0]; best_d2 = 1e18
    for i in range(len(xs)-1):
        x1,y1 = xs[i], ys[i]
        x2,y2 = xs[i+1], ys[i+1]
        vx, vy = x2-x1, y2-y1
        wx, wy = x - x1, y - y1
        seg_len2 = vx*vx + vy*vy
        if seg_len2 < 1e-9:
            t = 0.0
        else:
            t = max(0.0, min(1.0, (wx*vx + wy*vy)/seg_len2))
        px = x1 + t*vx
        py = y1 + t*vy
        d2 = (x - px)**2 + (y - py)**2
        if d2 < best_d2:
            best_d2 = d2
            best_s = ss[i] + math.sqrt((px - x1)**2 + (py - y1)**2)
    return best_s

def project_xy_to_ref_sd(ref: dict, x: float, y: float):
    """
    (x,y)를 ref polyline에 정사영하여 (s_e, d_e)를 반환.
    d_e는 '좌측이 +', '우측이 -' 인 부호를 가짐.
    """
    import math

    ss = ref["s"]; xs = ref["x"]; ys = ref["y"]; yaws = ref["yaw"]
    best = {"d2": 1e18, "s": ss[0], "i": 0, "t": 0.0}

    for i in range(len(xs)-1):
        x1,y1 = xs[i], ys[i]
        x2,y2 = xs[i+1], ys[i+1]
        vx, vy = x2-x1, y2-y1
        wx, wy = x - x1, y - y1
        seg2 = vx*vx + vy*vy
        t = 0.0 if seg2 < 1e-12 else max(0.0, min(1.0, (wx*vx + wy*vy)/seg2))
        px = x1 + t*vx
        py = y1 + t*vy
        d2 = (x - px)**2 + (y - py)**2
        if d2 < best["d2"]:
            best.update({"d2": d2, "s": ss[i] + math.hypot(px-x1, py-y1), "i": i, "t": t})

    i = best["i"]; t = best["t"]
    # 보간된 yaw
    yaw = yaws[i] + t*(yaws[i+1] - yaws[i])

    # 좌측 법선: n_left = [-sin, +cos]  (좌=+, 우=-)
    nx, ny = -math.sin(yaw), math.cos(yaw)

    # 실제 좌표 - 투영점 벡터
    px = xs[i] + t*(xs[i+1] - xs[i])
    py = ys[i] + t*(ys[i+1] - ys[i])
    dx = x - px
    dy = y - py

    d_signed = dx*nx + dy*ny   # 좌측이 +, 우측이 -
    return best["s"], d_signed
