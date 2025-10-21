from __future__ import annotations
from typing import List, Tuple, Optional
from dataclasses import dataclass
from behavior.behavior_planner import Vehicle, LANE_WIDTH, BehaviorConfig, desired_speed
from behavior.idm import IDMParams, idm_accel
from behavior.mobil import MOBILParams, mobil_decision

@dataclass
class SupervisorLimits:
    v_max: float = 15.0
    a_max: float = 6.0
    j_max: float = 20.0
    kappa_max: float = 0.25

def _pick_leader_follower(ego: Vehicle, others: List[Vehicle], lane_idx: int, tol: float=0.75) -> Tuple[Optional[Vehicle], Optional[Vehicle]]:
    lane_center = lane_idx * LANE_WIDTH
    leader, follower = None, None
    best_s = 1e9; best_back = 1e9
    for o in others:
        if abs(o.d - lane_center) > tol*LANE_WIDTH: continue
        if o.s > ego.s and o.s < best_s:
            best_s = o.s; leader = o
        if o.s < ego.s and (ego.s - o.s) < best_back:
            best_back = (ego.s - o.s); follower = o
    return leader, follower

def select_best_safe(ego: Vehicle, lane_idx: int, others: List[Vehicle], cfg: BehaviorConfig, limits: SupervisorLimits):
    idm_p = cfg.idm
    mobil_p = cfg.mobil
    candidates = [li for li in [lane_idx, lane_idx+1, lane_idx-1] if 0 <= li <= 2]
    lane_scores = {}
    for li in candidates:
        lead, foll = _pick_leader_follower(ego, others, li)
        v_t = desired_speed(ego, lead, cfg)
        a_old = 0.0
        a_new = v_t - ego.v
        a_foll_new = None
        if foll is not None:
            gap_new = max(0.1, (ego.s - foll.s) - 4.0)
            dv_new  = foll.v - ego.v
            a_foll_new = idm_accel(foll.v, gap_new, dv_new, idm_p)
        ok = mobil_decision(a_old, a_new, a_foll_new, None, None, None, mobil_p) if li!=lane_idx else True
        lane_scores[li] = -a_new - (0.5 if ok and li!=lane_idx else 0.0)
    chosen_lane = min(lane_scores, key=lane_scores.get)
    idx = 0
    best = dict()
    costs = [lane_scores[k] for k in sorted(lane_scores.keys())]
    return idx, best, costs