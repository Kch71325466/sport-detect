"""统一多模态大模型适配层（OpenAI Chat Completions 兼容协议）。

Gemini / 通义千问 / OpenAI / 智谱 / 本地 Ollama、vLLM 等均提供兼容接口，切换只需改 .env。
"""
from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import ValidationError

from ..config import LLMSettings
from .schemas import Diagnosis


class VLMError(RuntimeError):
    pass


@dataclass
class VLMResult:
    diagnosis: Diagnosis
    raw: str
    model: str
    latency_ms: int


def image_to_data_url(jpeg_bytes: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")


def extract_json(text: str) -> dict[str, Any]:
    """容错解析：去掉 ```json 代码块，截取第一个 { 到最后一个 }。"""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("响应中没有 JSON 对象")
    return json.loads(text[start:end + 1])


class VLMClient:
    def __init__(self, cfg: LLMSettings):
        self.cfg = cfg

    def _post(self, messages: list[dict], json_mode: bool) -> str:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 1500,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.cfg.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=self.cfg.timeout) as client:
            r = client.post(f"{self.cfg.base_url}/chat/completions", json=payload, headers=headers)
        if r.status_code >= 400:
            raise VLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise VLMError(f"响应格式异常: {str(data)[:300]}") from e

    def diagnose(self, messages: list[dict], retries: int = 1) -> VLMResult:
        t0 = time.monotonic()
        json_mode = self.cfg.json_mode
        last_err: Exception | None = None
        convo = list(messages)
        for attempt in range(retries + 1):
            try:
                raw = self._post(convo, json_mode)
            except VLMError as e:
                # 部分服务不支持 response_format，自动降级重试
                if json_mode and "HTTP 400" in str(e):
                    json_mode = False
                    last_err = e
                    continue
                raise
            except httpx.HTTPError as e:
                last_err = e
                time.sleep(1.0)
                continue
            try:
                diag = Diagnosis.model_validate(extract_json(raw))
                return VLMResult(diag, raw, self.cfg.model, int((time.monotonic() - t0) * 1000))
            except (ValueError, ValidationError) as e:
                last_err = e
                convo = convo + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"输出不符合要求（{str(e)[:200]}）。请只输出符合格式的 JSON 对象。"},
                ]
        raise VLMError(f"大模型调用失败: {last_err}")
