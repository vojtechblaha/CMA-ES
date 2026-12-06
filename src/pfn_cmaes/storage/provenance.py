"""Record source identity, including in compute containers without Git."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path


def source_metadata(root: Path) -> dict:
    if shutil.which("git") is not None:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
        provider = "git"
    else:
        # The PBS wrapper checks the real snapshot with host Git before exporting
        # these values. Fail visibly unless both fields were explicitly supplied.
        commit = os.environ.get("CMAES_SOURCE_COMMIT", "")
        state = os.environ.get("CMAES_SOURCE_DIRTY")
        if state not in ("0", "1"):
            raise RuntimeError("Git is unavailable; supply host-verified CMAES_SOURCE_COMMIT and CMAES_SOURCE_DIRTY")
        dirty, provider = state == "1", "host_verified_environment"
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit):
        raise RuntimeError("Invalid source commit identifier")
    return {"commit": commit, "dirty": dirty, "provider": provider}
