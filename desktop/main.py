"""AI 智能运动姿态教练 · Windows 原生桌面应用程序入口。

使用内嵌 FastAPI 引擎 + Edge WebView2 原生桌面窗口（无需打开外部浏览器），
并提供原生文件选择器、Windows 离线语音（SAPI）、本地资源管理器打开与 .env 持久化。
"""
from __future__ import annotations

import argparse
import ctypes
import logging
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

# 确保源码模式与 PyInstaller 打包模式都能定位 backend/app
if getattr(sys, "frozen", False):
    _BUNDLE = Path(getattr(sys, "_MEIPASS")).resolve()
    _RUNTIME = Path(sys.executable).resolve().parent
    _BACKEND = _BUNDLE / "backend"
    _DESKTOP = _BUNDLE / "desktop"
else:
    _ROOT = Path(__file__).resolve().parent.parent
    _RUNTIME = _ROOT
    _BACKEND = _ROOT / "backend"
    _DESKTOP = _ROOT / "desktop"


def _init_stdio_for_windowed() -> Path:
    """PyInstaller console=False / pythonw 启动时 sys.stdout/stderr 为 None，重定向到本地日志避免 uvicorn 等库 isatty 崩溃。"""
    log_dir = _RUNTIME / "data"
    log_path = log_dir / "desktop.log"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        if log_path.exists() and log_path.stat().st_size > 2 * 1024 * 1024:
            log_path.write_text("", encoding="utf-8")
    except OSError:
        pass
    if sys.stdout is None or sys.stderr is None:
        try:
            fh = open(log_path, "a", encoding="utf-8", buffering=1)
        except OSError:
            fh = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = fh
        if sys.stderr is None:
            sys.stderr = fh
    return log_path


_LOG_PATH = _init_stdio_for_windowed()
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
if str(_DESKTOP) not in sys.path:
    sys.path.insert(0, str(_DESKTOP))

import uvicorn  # noqa: E402
from app.config import IS_FROZEN, RUNTIME_DIR, env_file_path, outputs_dir, reload_env  # noqa: E402
from app.main import app as fastapi_app  # noqa: E402
from app.session import manager  # noqa: E402
from tts_win import WinTTS  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, timeout_sec: float = 20.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}/api/health"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with opener.open(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.15)
    return False


def _set_windows_appid() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AI.PoseCoach.Desktop.1.0")
    except Exception:  # noqa: BLE001
        pass


def _upsert_env_file(path: Path, updates: dict[str, str]) -> None:
    lines: list[str] = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                out.append(f"{k}={updates[k]}")
                seen.add(k)
                continue
        out.append(line)
    for k, v in updates.items():
        if k not in seen:
            out.append(f"{k}={v}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


class DesktopBridge:
    """暴露给前端的 window.pywebview.api 原生桌面能力。"""

    def __init__(self, tts: WinTTS):
        self._window = None
        self._tts = tts

    def attach(self, window) -> None:
        self._window = window

    def get_desktop_info(self) -> dict[str, Any]:
        return {
            "is_desktop": True,
            "frozen": IS_FROZEN,
            "app_dir": str(RUNTIME_DIR),
            "outputs_dir": str(outputs_dir()),
            "native_tts": self._tts.available,
        }

    def pick_video_file(self) -> dict[str, Any]:
        """弹出原生 Windows 文件选择框，直接返回本地路径（免上传复制）。"""
        import webview

        if self._window is None:
            return {"ok": False, "cancelled": True}
        file_types = ("视频文件 (*.mp4;*.webm;*.mov;*.avi;*.mkv)", "所有文件 (*.*)")
        res = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=False,
            file_types=file_types,
        )
        if not res:
            return {"ok": False, "cancelled": True}
        chosen = Path(res[0]).resolve()
        return {"ok": True, "name": chosen.name, "source": f"file:{chosen}"}

    def open_outputs_folder(self) -> dict[str, Any]:
        folder = outputs_dir()
        if sys.platform == "win32":
            os.startfile(str(folder))
        return {"ok": True, "path": str(folder)}

    def open_output_file(self, filename: str) -> dict[str, Any]:
        target = (outputs_dir() / Path(filename).name).resolve()
        if not target.exists():
            return {"ok": False, "message": "文件不存在"}
        if sys.platform == "win32":
            os.startfile(str(target))
        return {"ok": True, "path": str(target)}

    def open_app_folder(self) -> dict[str, Any]:
        if sys.platform == "win32":
            os.startfile(str(RUNTIME_DIR))
        return {"ok": True, "path": str(RUNTIME_DIR)}

    def speak(self, text: str, rate: int = 0, interrupt: bool = False) -> dict[str, Any]:
        ok = self._tts.speak(str(text or ""), rate=int(rate), interrupt=bool(interrupt))
        return {"ok": ok}

    def save_llm_env(self, tier: str, base_url: str, api_key: str, model: str) -> dict[str, Any]:
        """把当前档位的 VLM 配置保存到程序同级目录 .env 并立即生效。"""
        prefix_map = {
            "cloud_flagship": "LLM_FLAGSHIP",
            "cloud_fast": "LLM_FAST",
            "local_ollama": "LLM_LOCAL",
        }
        prefix = prefix_map.get(tier, "LLM")
        updates: dict[str, str] = {}
        if base_url.strip():
            updates[f"{prefix}_BASE_URL"] = base_url.strip()
        if api_key.strip():
            updates[f"{prefix}_API_KEY"] = api_key.strip()
        if model.strip():
            updates[f"{prefix}_MODEL"] = model.strip()
        if not updates:
            return {"ok": False, "message": "没有可保存的非空配置项"}
        p = env_file_path()
        _upsert_env_file(p, updates)
        reload_env()
        return {"ok": True, "path": str(p), "message": f"已保存至 {p.name} 并立即生效"}

    def export_csv_file(self, exercise_id: str = "") -> dict[str, Any]:
        """使用原生 Windows 保存对话框导出训练记录 CSV。"""
        import webview
        from app.db import get_db

        if self._window is None:
            return {"ok": False, "cancelled": True}
        default_name = f"训练记录_{time.strftime('%Y%m%d')}.csv"
        res = self._window.create_file_dialog(
            webview.FileDialog.SAVE,
            directory=str(outputs_dir()),
            save_filename=default_name,
            file_types=("CSV 表格 (*.csv)", "所有文件 (*.*)"),
        )
        if not res:
            return {"ok": False, "cancelled": True}
        target = Path(res[0] if isinstance(res, (list, tuple)) else str(res))
        if target.suffix.lower() != ".csv":
            target = target.with_suffix(".csv")
        csv_text = get_db().export_reports_csv(exercise_id=exercise_id or None)
        target.write_text(csv_text, encoding="utf-8")
        return {"ok": True, "path": str(target), "message": f"已导出至 {target.name}"}


class EmbeddedServer:
    def __init__(self, port: int):
        self.port = port
        self._server = uvicorn.Server(
            uvicorn.Config(
                fastapi_app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
                use_colors=False,
                log_config=None,
            )
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        manager.stop()
        self._server.should_exit = True
        self._thread.join(timeout=3.0)


def _show_error_dialog(title: str, message: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
        except Exception:  # noqa: BLE001
            pass


def _run_self_test(port: int) -> tuple[bool, str]:
    """在打包环境中全链路自检 MediaPipe + YOLO-Pose + 规则报告 + SQLite。"""
    import json

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    def _req(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
        with opener.open(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    cfg = _req("GET", "/api/config")
    exercises = cfg.get("exercises", [])
    if len(exercises) < 9:
        return False, f"expected >=9 exercises, got {len(exercises)}"
    samples = cfg.get("samples", [])
    squat_sample = next((s for s in samples if s.get("name") == "squat_2.webm"), samples[0] if samples else None)
    if not squat_sample:
        return False, "no bundled sample video found"

    results: list[str] = []
    for idx, backend_name in enumerate(("mediapipe_full", "yolo_pose"), start=1):
        _req(
            "POST",
            "/api/session/start",
            {
                "source": squat_sample["source"],
                "exercise": "squat",
                "pose_backend": backend_name,
                "llm_tier": "offline_rule",
                "use_llm": False,
                "realtime": False,
                "save_images": True,
                "age_group": "adult",
                "mode": "standard",
            },
        )
        deadline = time.monotonic() + 30.0
        reps: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            st = _req("GET", "/api/health")
            reps = _req("GET", "/api/reports")
            if not st.get("running", False) and len(reps) >= idx:
                break
            time.sleep(0.15)
        if len(reps) < idx:
            return False, f"{backend_name} produced {len(reps)}/{idx} reports"
        latest = reps[0]
        rep_cnt = int((latest.get("set_summary") or {}).get("reps", latest.get("reps", 0)))
        if rep_cnt < 2:
            return False, f"{backend_name} rep_count={rep_cnt} < 2"
        score = (latest.get("diagnosis") or {}).get("score", latest.get("overall_score"))
        results.append(f"{backend_name}:reps={rep_cnt},score={score}")

    ins = _req("GET", "/api/insights")
    total_sets = int(ins.get("total_sets", 0))
    if total_sets < 2:
        return False, f"sqlite total_sets={total_sets} < 2"
    plans = _req("GET", "/api/plans")
    dash = _req("GET", "/api/fitness/dashboard")
    if len(plans) < 5 or len(dash.get("badges", [])) < 10:
        return False, f"fitness api check failed plans={len(plans)} badges={len(dash.get('badges', []))}"
    _req("POST", "/api/privacy/clear")
    return True, f"SELF_TEST_OK exercises={len(exercises)} plans={len(plans)} {' '.join(results)} db_sets={total_sets}"


def main() -> int:
    parser = argparse.ArgumentParser(description="AI 智能运动姿态教练桌面程序")
    parser.add_argument("--debug", action="store_true", help="打开 WebView2 开发者工具")
    parser.add_argument("--smoke-test", action="store_true", help="无头自检：验证内嵌服务与桌面桥接后退出")
    parser.add_argument("--self-test", action="store_true", help="完整自检：验证 MediaPipe/YOLO/报告/SQLite 后退出")
    args = parser.parse_args()

    _set_windows_appid()
    port = _find_free_port()
    server = EmbeddedServer(port)
    server.start()

    if not _wait_health(port):
        server.stop()
        msg = f"内嵌后端启动超时，详情请查看日志：{_LOG_PATH}"
        print(msg, file=sys.stderr)
        if not (args.smoke_test or args.self_test):
            _show_error_dialog("AI 智能运动姿态教练", msg)
        return 1

    tts = WinTTS()
    bridge = DesktopBridge(tts)

    if args.smoke_test or args.self_test:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{port}/api/config", timeout=5) as r:
                ok_cfg = r.status == 200
            with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as r:
                ok_ui = r.status == 200
            info = bridge.get_desktop_info()
            print(f"SMOKE_OK port={port} cfg={ok_cfg} ui={ok_ui} frozen={info['frozen']} tts={info['native_tts']}")
            ok_full = True
            if args.self_test:
                ok_full, detail = _run_self_test(port)
                print(detail)
            return 0 if (ok_cfg and ok_ui and ok_full) else 1
        finally:
            tts.close()
            server.stop()

    import webview

    url = f"http://127.0.0.1:{port}/"
    window = webview.create_window(
        title="AI 智能运动姿态教练",
        url=url,
        js_api=bridge,
        width=1380,
        height=880,
        min_size=(1024, 680),
        background_color="#0f131a",
        text_select=False,
    )
    bridge.attach(window)

    def _on_closing():
        manager.stop()

    window.events.closing += _on_closing

    icon_path = _DESKTOP / "app.ico"
    cache_dir = RUNTIME_DIR / "data" / "webview_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        webview.start(
            gui="edgechromium",
            debug=args.debug,
            private_mode=False,
            storage_path=str(cache_dir),
            icon=str(icon_path) if icon_path.exists() else None,
        )
    finally:
        tts.close()
        server.stop()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        try:
            _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(err + "\n")
        except OSError:
            pass
        if "--smoke-test" not in sys.argv and "--self-test" not in sys.argv:
            _show_error_dialog("AI 智能运动姿态教练 - 启动失败", f"程序启动异常，日志已写入：\n{_LOG_PATH}")
        sys.exit(1)
