from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Dict

from .idm import IDMParams, idm_accel
from .mobil import MOBILParams, mobil_decision

LANE_WIDTH = 3.5

@dataclass
class Vehicle:
    s: float
    d: float
    v: float

@dataclass
class BehaviorConfig:
    idm: IDMParams = IDMParams()
    mobil: MOBILParams = MOBILParams()
    v_ref: float = 12.0

def _find_leader(ego: Vehicle, others: List[Vehicle], lane_idx: int, tol_d: float=1.0) -> Optional[Vehicle]:
    lane_center = lane_idx * LANE_WIDTH
    ahead = [c for c in others if abs(c.d - lane_center) < tol_d and c.s > ego.s]
    if not ahead: return None
    return min(ahead, key=lambda c: c.s)

def _find_follower(ego: Vehicle, others: List[Vehicle], lane_idx: int, tol_d: float=1.0) -> Optional[Vehicle]:
    lane_center = lane_idx * LANE_WIDTH
    behind = [c for c in others if abs(c.d - lane_center) < tol_d and c.s < ego.s]
    if not behind: return None
    return max(behind, key=lambda c: c.s)

def desired_speed(ego: Vehicle, leader: Optional[Vehicle], cfg: BehaviorConfig) -> float:
    p = cfg.idm
    if leader is None:
        return min(cfg.v_ref, p.v0)
    gap = max(0.1, (leader.s - ego.s) - 4.0)
    dv  = ego.v - leader.v
    a   = idm_accel(ego.v, gap, dv, p)
    v1  = max(0.0, ego.v + 1.0 * a)
    v_cap_lead = max(0.0, leader.v + 0.3)
    s_star = p.s0 + max(0.0, ego.v * p.T + (ego.v * dv) / (2.0 * (p.a_max**0.5) * (p.b**0.5) + 1e-9))
    if gap < s_star:
        v1 = min(v1, leader.v * 0.7)
    return float(max(0.0, min(cfg.v_ref, p.v0, v1, v_cap_lead)))

def plan_behavior(ego: Vehicle, lane_idx: int, others: List[Vehicle], cfg: BehaviorConfig) -> Dict[str, float]:
    leader_cur = _find_leader(ego, others, lane_idx)
    follower_cur = _find_follower(ego, others, lane_idx)
    v_keep = desired_speed(ego, leader_cur, cfg)

    choices = [("LCL", lane_idx+1), ("KEEP", lane_idx), ("LCR", lane_idx-1)]
    choices = [(act, li) for act, li in choices if 0 <= li <= 2]

    best_action = "KEEP"
    best_gain = -1e9
    best_lane = lane_idx
    best_vref = v_keep

    for act, li in choices:
        leader_t = _find_leader(ego, others, li)
        follower_t = _find_follower(ego, others, li)
        v_t = desired_speed(ego, leader_t, cfg)

        a_ego_old = v_keep - ego.v
        a_ego_new = v_t - ego.v

        a_foll_new = None
        if follower_t is not None:
            gap_new = max(0.1, (ego.s - follower_t.s) - 4.0)
            dv_new  = follower_t.v - ego.v
            a_foll_new = idm_accel(follower_t.v, gap_new, dv_new, cfg.idm)

        ok = mobil_decision(a_ego_old, a_ego_new, a_foll_new, None, None, None, cfg.mobil)
        if ok:
            gain = (v_t - v_keep)
            if gain > best_gain:
                best_gain = gain
                best_action = act
                best_lane = li
                best_vref = v_t

    return dict(action=best_action, target_lane=best_lane, v_ref=best_vref)