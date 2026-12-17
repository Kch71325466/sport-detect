"""动作注册表：新增动作 = 新增 configs/exercises/<id>.yaml + 在此登记分析器类。"""
from __future__ import annotations

from .advanced import ADVANCED_ISSUE_TEXT, PullupAnalyzer, RDLAnalyzer
from .base import Event, ExerciseAnalyzer, RepRecord, Snapshot
from .dynamic import (DYNAMIC_ISSUE_TEXT, BicepCurlAnalyzer, LateralRaiseAnalyzer, LungeAnalyzer,
                      OverheadPressAnalyzer, PushupAnalyzer)
from .plank import ISSUE_TEXT as PLANK_ISSUES
from .plank import PlankAnalyzer
from .squat import ISSUE_TEXT as SQUAT_ISSUES
from .squat import SquatAnalyzer

ANALYZERS: dict[str, type[ExerciseAnalyzer]] = {
    "squat": SquatAnalyzer,
    "plank": PlankAnalyzer,
    "pushup": PushupAnalyzer,
    "bicep_curl": BicepCurlAnalyzer,
    "lunge": LungeAnalyzer,
    "lateral_raise": LateralRaiseAnalyzer,
    "overhead_press": OverheadPressAnalyzer,
    "rdl": RDLAnalyzer,
    "pullup": PullupAnalyzer,
}

ISSUE_TEXTS: dict[str, dict[str, str]] = {
    "squat": SQUAT_ISSUES,
    "plank": PLANK_ISSUES,
    **DYNAMIC_ISSUE_TEXT,
    **ADVANCED_ISSUE_TEXT,
}


def create_analyzer(exercise_cfg: dict, profile: dict, session_cfg: dict | None = None) -> ExerciseAnalyzer:
    cls = ANALYZERS.get(exercise_cfg["id"])
    if cls is None:
        raise KeyError(f"动作 {exercise_cfg['id']} 尚未实现分析器")
    return cls(exercise_cfg, profile, session_cfg)


__all__ = [
    "ANALYZERS", "ISSUE_TEXTS", "Event", "ExerciseAnalyzer", "RepRecord", "Snapshot",
    "SquatAnalyzer", "PlankAnalyzer", "PushupAnalyzer", "BicepCurlAnalyzer",
    "LungeAnalyzer", "LateralRaiseAnalyzer", "OverheadPressAnalyzer",
    "RDLAnalyzer", "PullupAnalyzer", "create_analyzer",
]
