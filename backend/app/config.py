"""配置加载（兼容源码开发模式与 PyInstaller 打包桌面程序模式）。"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

IS_FROZEN = bool(getattr(sys, "frozen", False))

if IS_FROZEN:
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS")).resolve()
    RUNTIME_DIR = Path(sys.executable).resolve().parent
    PROJECT_DIR = RUNTIME_DIR
    BACKEND_DIR = BUNDLE_DIR / "backend"
    FRONTEND_DIR = BUNDLE_DIR / "frontend"
else:
    BACKEND_DIR = Path(__file__).resolve().parent.parent
    PROJECT_DIR = BACKEND_DIR.parent
    BUNDLE_DIR = PROJECT_DIR
    RUNTIME_DIR = PROJECT_DIR
    FRONTEND_DIR = PROJECT_DIR / "frontend"

CONFIG_DIR = BACKEND_DIR / "configs"


def env_file_path() -> Path:
    return RUNTIME_DIR / ".env"


def reload_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(env_file_path(), override=True)
    except ImportError:  # pragma: no cover
        pass


reload_env()


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def settings() -> dict[str, Any]:
    return _load_yaml(CONFIG_DIR / "settings.yaml")


def resolve_path(rel: str) -> Path:
    """统一路径解析：
    - 开发模式：相对 backend/ 解析；
    - 打包桌面模式：可写目录（data/）落在 exe 同级目录，只读资源（models/samples）优先同级目录否则回退打包目录。
    """
    p = Path(rel)
    if p.is_absolute():
        return p
    if not IS_FROZEN:
        return (BACKEND_DIR / p).resolve()

    norm = str(rel).replace("\\", "/")
    if norm.startswith("../data"):
        sub = norm[len("../"):]
        return (RUNTIME_DIR / sub).resolve()
    if norm.startswith("../samples"):
        sub = norm[len("../"):]
        ext = (RUNTIME_DIR / sub).resolve()
        return ext if ext.exists() else (BUNDLE_DIR / sub).resolve()
    # 模型或其他只读资源：优先 exe 同级目录，其次内置 _internal/backend/
    ext_m = (RUNTIME_DIR / norm).resolve()
    if ext_m.exists():
        return ext_m
    return (BACKEND_DIR / norm).resolve()


def outputs_dir() -> Path:
    d = resolve_path(settings()["paths"]["outputs"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def uploads_dir() -> Path:
    d = resolve_path(settings()["paths"]["uploads"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def samples_dir() -> Path:
    return resolve_path(settings()["paths"]["samples"])


def db_path() -> Path:
    p = resolve_path(settings()["paths"].get("db", "../data/pose_coach.db"))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@lru_cache(maxsize=1)
def full_age_config() -> dict[str, Any]:
    return _load_yaml(CONFIG_DIR / "age_profiles.yaml")


@lru_cache(maxsize=1)
def age_profiles() -> dict[str, dict[str, Any]]:
    return full_age_config()["age_groups"]


def age_profile(group: str) -> dict[str, Any]:
    profiles = age_profiles()
    if group not in profiles:
        raise KeyError(f"未知年龄段: {group}，可选: {list(profiles)}")
    return {"id": group, **profiles[group]}


@lru_cache(maxsize=1)
def exercise_configs() -> dict[str, dict[str, Any]]:
    out = {}
    for p in sorted((CONFIG_DIR / "exercises").glob("*.yaml")):
        cfg = _load_yaml(p)
        out[cfg["id"]] = cfg
    return out


def exercise_config(exercise_id: str) -> dict[str, Any]:
    cfgs = exercise_configs()
    if exercise_id not in cfgs:
        raise KeyError(f"未知动作: {exercise_id}，可选: {list(cfgs)}")
    return cfgs[exercise_id]


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str
    model: str
    json_mode: bool
    timeout: float

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)


def llm_settings() -> LLMSettings:
    return LLMSettings(
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        api_key=os.getenv("LLM_API_KEY", ""),
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        json_mode=os.getenv("LLM_JSON_MODE", "true").lower() in ("1", "true", "yes"),
        timeout=float(os.getenv("LLM_TIMEOUT", "60")),
    )
