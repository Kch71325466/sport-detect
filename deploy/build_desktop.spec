# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 桌面应用打包配置（生成独立 Windows 桌面程序，无需浏览器与黑框控制台）。"""
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

SPEC_DIR = Path(SPECPATH).resolve()
ROOT = SPEC_DIR.parent

datas = [
    (str(ROOT / "backend" / "configs"), "backend/configs"),
    (str(ROOT / "backend" / "models"), "backend/models"),
    (str(ROOT / "frontend"), "frontend"),
    (str(ROOT / "samples"), "samples"),
    (str(ROOT / "desktop" / "app.ico"), "desktop"),
]
binaries = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "websockets",
    "websockets.legacy",
    "websockets.legacy.server",
    "multipart",
    "python_multipart",
    "comtypes",
    "comtypes.client",
    "comtypes.stream",
    "cv2",
    "PIL",
    "yaml",
    "httpx",
    "dotenv",
]

for pkg in ("mediapipe", "webview", "pythonnet", "clr_loader"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

binaries += collect_dynamic_libs("onnxruntime")
datas += collect_data_files("onnxruntime")

a = Analysis(
    [str(ROOT / "desktop" / "main.py")],
    pathex=[str(ROOT / "backend"), str(ROOT / "desktop")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib.tests", "pytest"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AI运动姿态教练",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ROOT / "desktop" / "app.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AI运动姿态教练",
)
