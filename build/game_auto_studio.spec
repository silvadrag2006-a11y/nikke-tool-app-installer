# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "config"), "config"),
    (str(ROOT / "games"), "games"),
    (str(ROOT / "assets"), "assets"),
]
binaries = []
hiddenimports = [
    "tools.roi_calibrator",
    "tools.asset_cropper",
    "tools.ui_tree_explorer",
    "ui.dashboard",
    "main",
    "windows_capture",
    "pydirectinput",
    "keyboard",
    "rapidfuzz",
    "jsonschema",
]

for pkg in ("rapidocr", "onnxruntime", "rfc3987_syntax"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    [str(ROOT / "app_entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "matplotlib",
        "scipy",
        "pandas",
        "torch",
        "torchvision",
        "IPython",
        "jupyter",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "lxml",
        "sqlalchemy",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="GameAutoStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=str(ROOT / "assets" / "app_icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="GameAutoStudio",
)
