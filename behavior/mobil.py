from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

@dataclass
class MOBILParams:
    polite: float = 0.3
    a_thr: float = 0.1
    b_safe: float = 3.0

def incentive(ego_new: float, ego_old: float,
              foll_new: Optional[float], foll_old: Optional[float],
              other_old: Optional[float], other_new: Optional[float],
              p: MOBILParams) -> float:
    dego = ego_new - ego_old
    dnew = 0.0 if foll_new is None else (foll_new - (foll_old if foll_old is not None else 0.0))
    dold = 0.0 if other_old is None else ((other_new if other_new is not None else 0.0) - other_old)
    return dego + p.polite * (dnew + dold)

def safety_ok(foll_new_accel: Optional[float], p: MOBILParams) -> bool:
    if foll_new_accel is None:
        return True
    return foll_new_accel >= -p.b_safe

def mobil_decision(ego_old_acc: float,
                   ego_new_acc: float,
                   foll_new_acc: Optional[float],
                   foll_old_acc: Optional[float],
                   other_old_acc: Optional[float],
                   other_new_acc: Optional[float],
                   p: MOBILParams) -> bool:
    inc = incentive(ego_new_acc, ego_old_acc, foll_new_acc, foll_old_acc, other_old_acc, other_new_acc, p)
    return inc > p.a_thr and safety_ok(foll_new_acc, p)