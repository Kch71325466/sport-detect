"""Windows 原生离线语音引擎（基于 SAPI.SpVoice，独立 STA 线程不阻塞 UI）。"""
from __future__ import annotations

import queue
import threading


class WinTTS:
    def __init__(self):
        self._q: queue.Queue[tuple[str, int, bool] | None] = queue.Queue(maxsize=16)
        self.available = False
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)

    def _worker(self) -> None:
        voice = None
        coinit = False
        try:
            import comtypes
            import comtypes.client

            comtypes.CoInitialize()
            coinit = True
            voice = comtypes.client.CreateObject("SAPI.SpVoice")
            # 优先选择中文桌面语音（如 Microsoft Huihui）
            for v in voice.GetVoices():
                desc = str(v.GetDescription()).lower()
                if "chinese" in desc or "zh" in desc or "huihui" in desc or "yaoyao" in desc:
                    voice.Voice = v
                    break
            self.available = True
        except Exception:  # noqa: BLE001
            self.available = False
        finally:
            self._ready.set()

        if not self.available or voice is None:
            return

        # SVSFlagsAsync=1, SVSFPurgeBeforeSpeak=2
        try:
            while True:
                item = self._q.get()
                if item is None:
                    try:
                        voice.Speak("", 1 | 2)
                    except Exception:  # noqa: BLE001
                        pass
                    break
                text, rate, interrupt = item
                try:
                    voice.Rate = max(-5, min(5, int(rate)))
                    flags = (1 | 2) if interrupt else 1
                    voice.Speak(text, flags)
                except Exception:  # noqa: BLE001
                    continue
        finally:
            if coinit:
                try:
                    import comtypes
                    comtypes.CoUninitialize()
                except Exception:  # noqa: BLE001
                    pass

    def speak(self, text: str, rate: int = 0, interrupt: bool = False) -> bool:
        if not self.available or not text:
            return False
        if interrupt:
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
        try:
            self._q.put_nowait((text, rate, interrupt))
            return True
        except queue.Full:
            return False

    def close(self) -> None:
        if not self.available:
            return
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=1.5)
