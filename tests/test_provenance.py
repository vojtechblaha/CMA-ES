import subprocess

import pytest

from pfn_cmaes.storage.provenance import source_metadata


def test_real_git_takes_precedence_over_environment(tmp_path, monkeypatch):
    monkeypatch.setattr("pfn_cmaes.storage.provenance.shutil.which", lambda name: "git")
    monkeypatch.setenv("CMAES_SOURCE_COMMIT", "f" * 40)

    def output(args, **kwargs):
        return "a" * 40 + "\n" if args[1] == "rev-parse" else " M tracked.py\n"

    monkeypatch.setattr("pfn_cmaes.storage.provenance.subprocess.check_output", output)
    assert source_metadata(tmp_path) == {"commit": "a" * 40, "dirty": True, "provider": "git"}


@pytest.mark.parametrize("state,dirty", [("0", False), ("1", True)])
def test_explicit_metadata_without_git(tmp_path, monkeypatch, state, dirty):
    monkeypatch.setattr("pfn_cmaes.storage.provenance.shutil.which", lambda name: None)
    monkeypatch.setenv("CMAES_SOURCE_COMMIT", "a" * 40)
    monkeypatch.setenv("CMAES_SOURCE_DIRTY", state)
    assert source_metadata(tmp_path) == {"commit": "a" * 40, "dirty": dirty, "provider": "host_verified_environment"}


@pytest.mark.parametrize("commit,state", [(None, None), ("a" * 40, None), ("bad", "0"), ("a" * 40, "unknown")])
def test_missing_or_invalid_metadata_fails(tmp_path, monkeypatch, commit, state):
    monkeypatch.setattr("pfn_cmaes.storage.provenance.shutil.which", lambda name: None)
    monkeypatch.delenv("CMAES_SOURCE_COMMIT", raising=False)
    monkeypatch.delenv("CMAES_SOURCE_DIRTY", raising=False)
    if commit is not None:
        monkeypatch.setenv("CMAES_SOURCE_COMMIT", commit)
    if state is not None:
        monkeypatch.setenv("CMAES_SOURCE_DIRTY", state)
    with pytest.raises(RuntimeError):
        source_metadata(tmp_path)


def test_broken_git_does_not_silently_use_environment(tmp_path, monkeypatch):
    monkeypatch.setattr("pfn_cmaes.storage.provenance.shutil.which", lambda name: "git")
    monkeypatch.setenv("CMAES_SOURCE_COMMIT", "a" * 40)
    monkeypatch.setenv("CMAES_SOURCE_DIRTY", "0")

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr("pfn_cmaes.storage.provenance.subprocess.check_output", fail)
    with pytest.raises(subprocess.CalledProcessError):
        source_metadata(tmp_path)
