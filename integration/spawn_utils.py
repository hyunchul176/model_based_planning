# -*- coding: utf-8 -*-
"""
Spawn utilities:
- resolve_spawn(world, spec): "idx:12" 또는 "xy:123.4,456.7[,yaw_deg]"로 스폰 지점 변환
- resolve_multiple_spawns(world, specs): 여러 개 한 번에
- offset_from_base(world, base_tf, lane_delta, s_offset): 기준 변환(base_tf)에서 차선/전방오프셋으로 위치 생성
"""
from __future__ import annotations
from typing import Tuple, List, Optional

try:
    import carla  # type: ignore
except Exception:
    carla = None


def parse_spawn_arg(arg: str):
    """
    arg 형태:
      - "idx:12"                -> 스폰포인트 인덱스 12
      - "xy:123.4,456.7,90"     -> x,y,yaw_deg
      - "xy:123.4,456.7"        -> x,y (yaw=0)
    """
    if arg.startswith("idx:"):
        idx = int(arg.split(":", 1)[1])
        return ("idx", idx)
    if arg.startswith("xy:"):
        nums = arg.split(":", 1)[1].split(",")
        x = float(nums[0]); y = float(nums[1])
        yaw = float(nums[2]) if len(nums) >= 3 else 0.0
        return ("xy", (x, y, yaw))
    raise ValueError(f"Unsupported spawn arg: {arg}")


def make_transform_from_xy(x: float, y: float, yaw_deg: float = 0.0, z: float = 0.8):
    if carla is None:
        raise ImportError("CARLA not installed")
    loc = carla.Location(x=float(x), y=float(y), z=float(z))
    rot = carla.Rotation(pitch=0.0, yaw=float(yaw_deg), roll=0.0)
    return carla.Transform(loc, rot)


def resolve_spawn(world, arg: str) -> "carla.Transform":
    """스폰 지정 문자열을 실제 Transform으로 변환."""
    kind, val = parse_spawn_arg(arg)
    if kind == "idx":
        idx = int(val)
        spawns = world.get_map().get_spawn_points()
        if not spawns:
            raise RuntimeError("No spawn points in map")
        if idx < 0 or idx >= len(spawns):
            raise IndexError(f"spawn idx {idx} out of range [0,{len(spawns)-1}]")
        tf = spawns[idx]
        # 살짝 띄워서 지면 충돌 방지
        tf.location.z = max(tf.location.z + 0.8, tf.location.z)
        return tf
    else:
        x, y, yaw = val
        return make_transform_from_xy(x, y, yaw, z=0.8)


def resolve_multiple_spawns(world, args: List[str]) -> List["carla.Transform"]:
    """여러 스폰 명세를 한 번에 변환."""
    return [resolve_spawn(world, a) for a in args]


def offset_from_base(world, base_tf: "carla.Transform",
                     lane_delta: int = 0, s_offset: float = 20.0) -> Optional["carla.Transform"]:
    """
    base_tf 기준으로 lane_delta(좌: +1, 우: -1) 및 진행방향 s_offset(m) 떨어진 위치 반환.
    s_offset < 0 이면 뒤쪽.
    """
    if carla is None:
        raise ImportError("CARLA not installed")
    m = world.get_map()
    w = m.get_waypoint(base_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if not w:
        return None

    # 차선 이동
    shifted = w
    for _ in range(abs(int(lane_delta))):
        shifted = shifted.get_left_lane() if lane_delta > 0 else shifted.get_right_lane()
        if not shifted:
            break
    if not shifted:
        shifted = w

    cand = None
    dist = max(5.0, abs(float(s_offset)))
    if s_offset >= 0:
        nxt = shifted.next(dist)
        if nxt:
            cand = nxt[0]
    else:
        prv = shifted.previous(dist)
        if prv:
            cand = prv[0]
    if cand is None:
        return None

    tf = carla.Transform(cand.transform.location, cand.transform.rotation)
    tf.location.z = max(tf.location.z + 1.2, cand.transform.location.z + 1.2)
    return tf
