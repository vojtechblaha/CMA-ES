#!/usr/bin/env python3
from __future__ import annotations
import importlib, os, sys
from importlib import metadata
from pathlib import Path

EXPECTED = {
    "numpy": "1.24.3", "scipy": "1.14.1", "pandas": "2.0.3",
    "scikit-learn": "1.6.1", "pflacco": "1.2.2", "tabpfn": "2.2.1",
}

def ver(name):
    try: return metadata.version(name)
    except metadata.PackageNotFoundError: return None

def main():
    failed = False
    print("Python:", sys.version.split()[0])
    if sys.version_info[:2] != (3, 11):
        print("ERROR: use CPython 3.11.x"); failed = True
    for k,v in EXPECTED.items():
        got=ver(k); ok=got==v
        print(f"{k}: {got} expected={v} [{'OK' if ok else 'MISMATCH'}]")
        failed |= not ok
    # On Windows, import torch before NumPy/SciPy/sklearn.  With some binary
    # combinations the reverse order can make Windows fail while initializing
    # torch\\lib\\c10.dll with WinError 1114 even though torch itself is
    # installed correctly.  main_probe.py uses the same bootstrap rule.
    import_order = [
        "torch", "tabpfn", "pflacco.deep_ela",
        "numpy", "scipy", "pandas", "sklearn", "pflacco",
        "numdifftools", "pflacco.classical_ela_features",
        "cma", "cocoex", "ripser",
    ]
    for m in import_order:
        try:
            importlib.import_module(m); print(f"import {m}: OK")
        except Exception as exc:
            print(f"import {m}: FAILED: {exc}"); failed=True
    try:
        import torch
        print("torch:", torch.__version__, "cuda-build:", torch.version.cuda, "cuda-available:", torch.cuda.is_available())
        if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0))
    except Exception: pass
    root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root/'src'))
    try:
        from landscape_embeddings.embedders.registry import CANONICAL_APPROACHES
        print("registered approaches:", len(CANONICAL_APPROACHES))
        for a in CANONICAL_APPROACHES: print("  -",a)
    except Exception as exc:
        print("registry: FAILED",exc); failed=True
    return 1 if failed else 0
if __name__=='__main__': raise SystemExit(main())
