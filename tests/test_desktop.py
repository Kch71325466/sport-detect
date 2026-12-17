"""桌面壳与打包配置验证测试。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
DESKTOP = ROOT / "desktop"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(DESKTOP))

from main import DesktopBridge, _upsert_env_file  # noqa: E402
from tts_win import WinTTS  # noqa: E402


def test_desktop_env_upsert(tmp_path: Path):
    env_p = tmp_path / ".env"
    env_p.write_text("# comment\nLLM_FAST_MODEL=old\nKEEP=1\n", encoding="utf-8")
    _upsert_env_file(env_p, {"LLM_FAST_MODEL": "gemini-2.5-flash", "LLM_FAST_API_KEY": "sk-test"})
    text = env_p.read_text(encoding="utf-8")
    assert "LLM_FAST_MODEL=gemini-2.5-flash" in text
    assert "LLM_FAST_API_KEY=sk-test" in text
    assert "KEEP=1" in text


def test_desktop_bridge_and_smoke_subprocess():
    tts = WinTTS()
    try:
        bridge = DesktopBridge(tts)
        info = bridge.get_desktop_info()
        assert info["is_desktop"] is True
        assert Path(info["outputs_dir"]).exists()
    finally:
        tts.close()

    res = subprocess.run(
        [sys.executable, str(DESKTOP / "main.py"), "--smoke-test"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "SMOKE_OK" in res.stdout
    assert (DESKTOP / "app.ico").exists()
    assert (ROOT / "deploy" / "build_desktop.spec").exists()
