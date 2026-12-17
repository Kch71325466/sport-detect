"""诊断报告结构（大模型输出与离线规则输出共用）。"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Status = Literal["pass", "warning", "error", "not_visible", "unchecked"]


class ChecklistItem(BaseModel):
    id: str
    name: str = ""
    status: Status
    evidence: str = ""

    @field_validator("status", mode="before")
    @classmethod
    def _norm_status(cls, v):
        v = str(v).strip().lower()
        alias = {"ok": "pass", "good": "pass", "warn": "warning", "fail": "error",
                 "bad": "error", "invisible": "not_visible", "n/a": "not_visible"}
        return alias.get(v, v)


class Issue(BaseModel):
    issue: str
    cue: str = ""          # 简短改进口令
    why: str = ""          # 为什么重要


class Diagnosis(BaseModel):
    checklist: list[ChecklistItem] = Field(default_factory=list)
    score: int = Field(ge=0, le=100)
    summary: str = ""
    top_issues: list[Issue] = Field(default_factory=list)
    voice_feedback: str = ""
    regression_suggestion: Optional[str] = None
    safety_note: Optional[str] = None

    @field_validator("score", mode="before")
    @classmethod
    def _clip_score(cls, v):
        try:
            return max(0, min(100, int(round(float(v)))))
        except (TypeError, ValueError):
            return 0

    @field_validator("top_issues")
    @classmethod
    def _max_two(cls, v):
        return v[:2]  # 一次最多给 2 条改进点


JSON_SCHEMA_HINT = """{
  "checklist": [{"id": "核对项id", "name": "核对项名称", "status": "pass|warning|error|not_visible", "evidence": "图像或数值依据（引用拼图编号，如‘图3’）"}],
  "score": 0-100 的整数,
  "summary": "一句话总体评价",
  "top_issues": [{"issue": "最需要改进的问题", "cue": "简短口令", "why": "为什么重要"}],
  "voice_feedback": "30字以内、适合语音播报的口语化建议",
  "regression_suggestion": "需要降阶时给出替代动作，否则为 null",
  "safety_note": "存在受伤风险时的提醒，否则为 null"
}"""
