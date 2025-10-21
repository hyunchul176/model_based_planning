# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict

from behavior.behavior_planner import BehaviorConfig
from behavior.idm import IDMParams
from behavior.mobil import MOBILParams

def apply_cost_weights(weights: Dict[str, float]) -> None:
    """planning.cost 모듈에 DEFAULT_WEIGHTS가 있으면 덮어쓴다."""
    try:
        import planning.cost as pc
        if hasattr(pc, "DEFAULT_WEIGHTS") and isinstance(pc.DEFAULT_WEIGHTS, dict):
            pc.DEFAULT_WEIGHTS.update(weights)
    except Exception:
        pass

@dataclass
class StylePreset:
    name: str
    behavior_cfg: BehaviorConfig
    cost_weights: Dict[str, float]
    a_lat_max: float  # 곡률 기반 속도상한용 횡가속 한계(m/s^2)

PRESETS: Dict[str, StylePreset] = {
    # 보수적: 넉넉한 헤드웨이, 낮은 최대속도/가속, 완만한 궤적 선호
    "conservative": StylePreset(
        name="conservative",
        behavior_cfg=BehaviorConfig(
            idm=IDMParams(v0=16.0, a_max=2.0, b=3.0, T=1.4, s0=2.0, delta=4.0),
            mobil=MOBILParams(polite=0.35, a_thr=0.12, b_safe=3.2),
            v_ref=12.0,
        ),
        cost_weights={
            "w_smooth": 1.4,
            "w_kappa": 1.2,
            "w_progress": 0.9,
            "w_lateral": 0.45,
        },
        a_lat_max=2.2,
    ),
    # 일반: 균형 추구 (디폴트)
    "normal": StylePreset(
        name="normal",
        behavior_cfg=BehaviorConfig(
            idm=IDMParams(v0=18.0, a_max=2.5, b=3.0, T=1.2, s0=2.0, delta=4.0),
            mobil=MOBILParams(polite=0.3, a_thr=0.10, b_safe=3.0),
            v_ref=14.0,
        ),
        cost_weights={
            "w_smooth": 1.1,
            "w_kappa": 1.0,
            "w_progress": 1.2,
            "w_lateral": 0.35,
        },
        a_lat_max=2.8,
    ),
    # 공격적: 짧은 헤드웨이, 높은 속도/가속, 진행 보상 강화, 차선변경 더 적극
    "aggressive": StylePreset(
        name="aggressive",
        behavior_cfg=BehaviorConfig(
            idm=IDMParams(v0=22.0, a_max=3.5, b=3.0, T=0.9, s0=1.2, delta=4.0),
            mobil=MOBILParams(polite=0.08, a_thr=0.04, b_safe=2.5),
            v_ref=18.0,
        ),
        cost_weights={
            "w_smooth": 0.8,
            "w_kappa": 0.7,
            "w_progress": 1.9,
            "w_lateral": 0.22,
        },
        a_lat_max=3.6,
    ),
}

def get_preset(name: str) -> StylePreset:
    key = (name or "normal").lower()
    return PRESETS.get(key, PRESETS["normal"])
