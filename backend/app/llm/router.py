"""多模型 VLM 路由层：支持 云端旗舰 / 云端轻量 / 本地开源 VLM（Ollama/vLLM）/ 纯离线规则。"""
from __future__ import annotations

import os
from typing import Any

import httpx

from ..config import LLMSettings, llm_settings, settings
from .client import VLMClient


def resolve_llm_tier(
    tier: str = "cloud_fast",
    override: dict[str, Any] | None = None,
) -> tuple[str, LLMSettings | None]:
    """根据路由档位返回 (实际生效档位, LLMSettings|None)。"""
    ov = override or {}
    if tier == "offline_rule":
        return "offline_rule", None

    cfg_tiers = settings().get("llm_tiers", {})
    tcfg = cfg_tiers.get(tier, {})
    base_default = llm_settings()

    if tier == "cloud_flagship":
        base_url = os.getenv("LLM_FLAGSHIP_BASE_URL") or os.getenv("LLM_BASE_URL") or tcfg.get("base_url") or base_default.base_url
        api_key = os.getenv("LLM_FLAGSHIP_API_KEY") or os.getenv("LLM_API_KEY") or ""
        model = os.getenv("LLM_FLAGSHIP_MODEL") or tcfg.get("model") or os.getenv("LLM_MODEL") or "gpt-4o"
    elif tier == "local_ollama":
        base_url = os.getenv("LLM_LOCAL_BASE_URL") or tcfg.get("base_url") or "http://localhost:11434/v1"
        api_key = os.getenv("LLM_LOCAL_API_KEY") or tcfg.get("api_key") or "ollama"
        model = os.getenv("LLM_LOCAL_MODEL") or tcfg.get("model") or "qwen2.5vl:7b"
    else:
        tier = "cloud_fast"
        base_url = os.getenv("LLM_FAST_BASE_URL") or os.getenv("LLM_BASE_URL") or tcfg.get("base_url") or base_default.base_url
        api_key = os.getenv("LLM_FAST_API_KEY") or os.getenv("LLM_API_KEY") or ""
        model = os.getenv("LLM_FAST_MODEL") or tcfg.get("model") or os.getenv("LLM_MODEL") or "gpt-4o-mini"

    if ov.get("base_url"):
        base_url = str(ov["base_url"]).strip()
    if ov.get("api_key"):
        api_key = str(ov["api_key"]).strip()
    if ov.get("model"):
        model = str(ov["model"]).strip()

    json_mode = ov.get("json_mode") if ov.get("json_mode") is not None else tcfg.get("json_mode", base_default.json_mode)
    llm_cfg = LLMSettings(
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        model=model,
        json_mode=bool(json_mode),
        timeout=float(tcfg.get("timeout", base_default.timeout)),
    )
    return tier, llm_cfg


def available_llm_tiers() -> list[dict[str, Any]]:
    cfg_tiers = settings().get("llm_tiers", {})
    out = []
    for tid in ("cloud_flagship", "cloud_fast", "local_ollama", "offline_rule"):
        tcfg = cfg_tiers.get(tid, {})
        _, resolved = resolve_llm_tier(tid)
        configured = True if tid == "offline_rule" else bool(resolved and resolved.enabled)
        out.append({
            "id": tid,
            "label": tcfg.get("label", tid),
            "desc": tcfg.get("desc", ""),
            "model": resolved.model if resolved else "本地规则引擎",
            "base_url": resolved.base_url if resolved else "",
            "configured": configured,
            "offline_private": tid in ("local_ollama", "offline_rule"),
        })
    return out


def probe_vlm_endpoint(tier: str, override: dict[str, Any] | None = None) -> dict[str, Any]:
    """轻量探测目标 VLM（或本地 Ollama）接口是否连通。"""
    eff_tier, cfg = resolve_llm_tier(tier, override)
    if cfg is None:
        return {"ok": True, "tier": eff_tier, "message": "纯离线规则模式无需网络连通"}
    if not cfg.enabled:
        return {"ok": False, "tier": eff_tier, "message": "尚未填写 API Key"}
    try:
        headers = {"Authorization": f"Bearer {cfg.api_key}"}
        with httpx.Client(timeout=8.0, trust_env=False if "localhost" in cfg.base_url or "127.0.0.1" in cfg.base_url else True) as client:
            r = client.get(f"{cfg.base_url}/models", headers=headers)
        if r.status_code < 400:
            return {"ok": True, "tier": eff_tier, "model": cfg.model, "message": f"接口连通正常 ({cfg.model})"}
        # 部分兼容网关没有 /models 路由，尝试一次极简对话探测
        _ = VLMClient(cfg)
        return {"ok": False, "tier": eff_tier, "message": f"HTTP {r.status_code}: {r.text[:160]}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "tier": eff_tier, "message": f"连接失败: {e}"}
