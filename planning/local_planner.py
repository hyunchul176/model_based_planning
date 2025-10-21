import numpy as np
from planning.lattices import sample_lattice
from planning.constraints import filter_hard
from planning.cost import path_cost
from planning import collision as collision_mod
import numpy as np
from core.frenet_geom import sd_to_xy
# from core.frenet_geom import sd_to_xy

def plan_local(s0, v0, a0, d0, cfg_planner, limits, weights, ref_centerline=None,
               others_sd=None, ego_radius=1.15, oth_radius=1.15,
               proximity_cost_weight=None, proximity_threshold=None):
    """
    Lattice 로컬 플래너
    1) s/d 샘플 생성
    2) 제약 필터링
    3) 비용 평가
    4) (s,d) → (x,y,yaw) 변환
    5) 최소 비용 궤적 선택
    """
    # 1) 샘플 생성
    candidates = sample_lattice(
        s0, v0, a0, d0,
        T=cfg_planner.get("T", 3.0),
        Ns=cfg_planner.get("Ns", 8),
        Nd=cfg_planner.get("Nd", 7),
        d_max=cfg_planner.get("d_max", 3.5),
        d_center=cfg_planner.get("d_center", None),
    )

    # 2) 하드 제약 필터링
    candidates = filter_hard(candidates, limits)

    # obstacle collision cull in (s,d)
    if others_sd:
        survivors = []
        for tr in candidates:
            s_arr = tr.get("s", [])
            d_arr = tr.get("d", [])
            if not collision_mod.any_point_collides_sd(s_arr, d_arr, others_sd, ego_radius, oth_radius):
                survivors.append(tr)
        candidates = survivors

    # 3) 비용 계산
    costs = [path_cost(tr, weights) for tr in candidates]

    # optional proximity cost to obstacles in (s,d)
    if others_sd and candidates:
        w = proximity_cost_weight if proximity_cost_weight is not None else float(cfg_planner.get("proximity_cost_weight", 0.0))
        thr = proximity_threshold if proximity_threshold is not None else float(cfg_planner.get("proximity_threshold", 7.5))
        if w > 0.0:
            new_costs = []
            import numpy as _np
            for tr, base in zip(candidates, costs):
                s_arr = _np.asarray(tr.get("s", []), dtype=float)
                d_arr = _np.asarray(tr.get("d", []), dtype=float)
                pen = 0.0
                if len(s_arr):
                    for os, od in others_sd:
                        dmin = float(_np.min(_np.hypot(s_arr - float(os), d_arr - float(od))))
                        if dmin < thr:
                            pen += (thr - dmin) / max(thr, 1e-3)
                new_costs.append(base + w * pen)
            costs = new_costs


    # optional proximity cost to obstacles in (s,d)
    if others_sd and candidates:
        w = proximity_cost_weight if proximity_cost_weight is not None else float(cfg_planner.get("proximity_cost_weight", 0.0))
        thr = proximity_threshold if proximity_threshold is not None else float(cfg_planner.get("proximity_threshold", 7.5))
        if w > 0.0:
            new_costs = []
            for tr, base in zip(candidates, costs):
                s_arr = np.asarray(tr.get("s", []), dtype=float)
                d_arr = np.asarray(tr.get("d", []), dtype=float)
                pen = 0.0
                for os, od in others_sd:
                    if s_arr.size:
                        dmin = float(np.min(np.hypot(s_arr - float(os), d_arr - float(od))))
                    else:
                        dmin = float("inf")
                    if dmin < thr:
                        pen += (thr - dmin) / max(thr, 1e-3)
                new_costs.append(base + w*pen)
            costs = new_costs

    # optional proximity cost to obstacles in (s,d)
    if others_sd and candidates:
        w = proximity_cost_weight if proximity_cost_weight is not None else float(cfg_planner.get("proximity_cost_weight", 0.0))
        thr = proximity_threshold if proximity_threshold is not None else float(cfg_planner.get("proximity_threshold", 7.5))
        if w > 0.0:
            new_costs = []
            for tr, base in zip(candidates, costs):
                s_arr = np.asarray(tr.get("s", []), dtype=float)
                d_arr = np.asarray(tr.get("d", []), dtype=float)
                pen = 0.0
                for os, od in others_sd:
                    if s_arr.size:
                        dmin = float(np.min(np.hypot(s_arr - float(os), d_arr - float(od))))
                        if dmin < thr:
                            pen += (thr - dmin) / max(1e-3, thr)
                new_costs.append(base + w * pen)
            costs = new_costs

    # 4) (s,d) → (x,y,yaw) 변환
    if ref_centerline is not None:
        for tr in candidates:
            xs, ys, yaws = [], [], []
            for si, di in zip(tr["s"], tr["d"]):
                xw, yw, ywaw = sd_to_xy(ref_centerline, float(si), float(di))
                xs.append(xw); ys.append(yw); yaws.append(ywaw)
            tr["x"] = xs; tr["y"] = ys; tr["yaw"] = yaws

    # 5) 최소 비용 궤적 선택
    if not costs:
        return None, None, [], []
    best_idx = int(np.argmin(costs))
    best_traj = candidates[best_idx]

    return best_idx, best_traj, costs, candidates
