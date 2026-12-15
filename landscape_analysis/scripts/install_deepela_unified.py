#!/usr/bin/env python3
"""Install the official DeepELA extension into the already installed pflacco.

This intentionally does NOT run upstream install.sh because that script replaces
pflacco and resolves its old numerical dependency pins. We copy the official
extension package into the active environment instead, preserving the unified
runtime selected by this project.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def main() -> int:
    # DeepELA upstream requirements.txt currently contains:
    # einops, glob2, lightning, torch, tqdm, PyYAML.  Validate these before
    # copying the extension so installation failures are actionable.
    required_modules = {
        "einops": "einops",
        "glob2": "glob2",
        "lightning": "lightning",
        "torch": "torch",
        "tqdm": "tqdm",
        "yaml": "PyYAML",
    }
    missing = []
    import importlib.util

    for module_name, package_name in required_modules.items():
        if importlib.util.find_spec(module_name) is None:
            missing.append(package_name)
    if missing:
        print(
            "ERROR: missing DeepELA runtime dependencies: "
            + ", ".join(sorted(set(missing)))
            + ". Install requirements-unified.txt before DeepELA."
        )
        return 2

    try:
        import pflacco
    except Exception as exc:
        print(f"ERROR: pflacco must be installed first: {exc}")
        return 2
    dest_root = Path(pflacco.__file__).resolve().parent
    rev = os.environ.get("DEEP_ELA_REV", "c0368677461f96a17536111ee947bf111e8b8425")
    with tempfile.TemporaryDirectory(prefix="deepela-") as td:
        repo = Path(td) / "deep_ela"
        cmd = ["git", "clone", "--depth", "1"]
        cmd += ["https://github.com/mvseiler/deep_ela.git", str(repo)]
        try:
            subprocess.run(cmd, check=True)
            if rev != "HEAD":
                # --branch accepts branch/tag names, but not a pinned commit SHA.
                subprocess.run(["git", "-C", str(repo), "fetch", "--depth", "1", "origin", rev], check=True)
                subprocess.run(["git", "-C", str(repo), "checkout", "--detach", "FETCH_HEAD"], check=True)
            actual_revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        except FileNotFoundError:
            print("ERROR: git is required to install DeepELA.")
            return 2
        src = repo / "deep_ela"
        if not src.is_dir():
            print(f"ERROR: upstream DeepELA package not found at {src}")
            return 2
        dest = dest_root / "deep_ela"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        (dest / "source_revision.txt").write_text(actual_revision + "\n", encoding="utf-8")
    try:
        import importlib

        importlib.invalidate_caches()
        importlib.import_module("pflacco.deep_ela")
    except Exception as exc:
        print(f"ERROR: DeepELA copy completed but import failed: {exc}")
        return 1
    print(f"DeepELA {actual_revision} installed into {dest_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
