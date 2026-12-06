"""Make the local ``src`` package importable when running root scripts directly.

The project uses the standard ``src/`` layout.  Installing the project with
``python -m pip install -e .`` remains the preferred development setup, but the
command-line scripts are intentionally also runnable immediately after
unpacking the repository/ZIP.
"""
from __future__ import annotations

import sys
from pathlib import Path


def ensure_src_on_path() -> Path:
    root = Path(__file__).resolve().parent
    src = root / "src"
    if src.is_dir():
        src_str = str(src)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
    return root


def preload_torch_on_windows() -> bool:
    """Preload PyTorch before NumPy/SciPy/sklearn native DLLs on Windows.

    Recent PyTorch Windows wheels can raise ``WinError 1114`` when ``torch`` is
    imported only after another package has already loaded conflicting native
    runtimes. Importing torch first avoids that loader-order problem. The
    function is intentionally optional: classical ELA environments do not need
    PyTorch and therefore remain usable when torch is not installed.
    """
    if sys.platform != "win32":
        return False
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return False
        raise
    return True
