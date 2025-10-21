from __future__ import annotations
from typing import List, Dict
import math

try:
    import carla
except Exception:
    carla = None


def _select_indices(num: int, k: int, include: int | None) -> list[int]:
    """0..num-1 중 최대 k개를 균등 간격으로 뽑되 include는 항상 포함."""
    if num <= 0:
        return []
    if k >= num:
        base = list(range(num))
        if include is not None and include not in base:
            base.append(include)
        return sorted(set(base))

    step = (num - 1) / max(1, k - 1)
    picks = {int(round(i * step)) for i in range(k)}
    if include is not None:
        picks.add(int(include))
    arr = sorted(picks)
    if len(arr) > k:
        step2 = (len(arr) - 1) / max(1, k - 1)
        arr = sorted({arr[int(round(j * step2))] for j in range(k)})
    return arr


def draw_lattice(world,
                 ego_tf,
                 candidates: List[Dict],
                 best_idx: int,
                 life_time: float = 0.8,
                 max_draw: int = 15,
                 life_cand: float = 0.06,   # 후보 궤적 수명
                 life_best: float = 0.18):  # 최적 궤적 수명
    """
    후보 중 최대 max_draw개만 균등 간격으로 표시.
    후보는 어둡고 얇게, 최적은 약간 더 진하고 두껍게.
    life_cand/life_best로 겹침 방지.
    """
    if world is None or carla is None:
        return

    dbg = world.debug
    N = len(candidates)
    if N == 0:
        return

    draw_ids = _select_indices(N, max_draw, include=best_idx)

    # 어둡고 은은한 색상
    COL_CAND = carla.Color(0, 140, 0, 1)      # 어두운 초록
    COL_BEST = carla.Color(200, 30, 20, 2)   # 어두운 빨강
    THICK_CAND = 0.012
    THICK_BEST = 0.018

    for i in draw_ids:
        if i < 0 or i >= N:
            continue
        tr = candidates[i]
        xs, ys = tr.get("x"), tr.get("y")
        if not xs or not ys or len(xs) < 2:
            continue
        is_best = (i == best_idx)
        color = COL_BEST if is_best else COL_CAND
        thick = THICK_BEST if is_best else THICK_CAND
        life = life_best if is_best else life_cand

        for k in range(len(xs) - 1):
            a = carla.Location(x=float(xs[k]), y=float(ys[k]), z=1.0)
            b = carla.Location(x=float(xs[k+1]), y=float(ys[k+1]), z=1.0)
            dbg.draw_line(a, b, thickness=thick, color=color, life_time=life)
