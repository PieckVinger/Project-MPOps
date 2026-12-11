"""Helpers to link Git, DVC, Hydra, and MLflow with automatic local fallback."""

from __future__ import annotations

import hashlib
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import mlflow
from omegaconf import DictConfig, OmegaConf


def git_sha() -> str:
    """Return the short Git commit SHA of HEAD, or 'no-git' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-git"


def data_hash(path: str | Path) -> str:
    """Return the MD5 hash from the DVC pointer (.dvc), or compute file MD5 as fallback."""
    file_path = Path(path)
    pointer = Path(f"{file_path}.dvc")
    if pointer.exists():
        match = re.search(r"md5:\s*([0-9a-f]{32})", pointer.read_text(encoding="utf-8"))
        if match:
            return match.group(1)

    if file_path.exists():
        return hashlib.md5(file_path.read_bytes()).hexdigest()

    return "unknown"


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dictionary (such as a Hydra config) into dot-separated keys."""
    flat: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}."))
        elif isinstance(value, list):
            flat[name] = ",".join(str(v) for v in value)
        else:
            flat[name] = value
    return flat


def _to_file_uri(uri: str) -> str:
    """Convert a relative 'file:./...' URI into a cross-platform absolute file URI."""
    if uri.startswith("file:"):
        raw = uri.removeprefix("file:").lstrip("/")
        if raw.startswith(".") or (len(raw) > 1 and raw[1] != ":"):
            return Path(raw).resolve().as_uri()
    return uri


def _is_server_reachable(uri: str, timeout: float = 2.0) -> bool:
    """Return True if an HTTP(S) MLflow server responds within timeout seconds."""
    if not uri.startswith(("http://", "https://")):
        return True
    try:
        with urllib.request.urlopen(uri, timeout=timeout):
            return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def configure_mlflow(tracking_uri: str, fallback_uri: str, experiment_name: str) -> str:
    """Point MLflow at tracking_uri, falling back to a local store if unreachable."""
    if _is_server_reachable(tracking_uri):
        active_uri = tracking_uri
    else:
        active_uri = _to_file_uri(fallback_uri)
        print(f"[MLflow] Server '{tracking_uri}' unreachable -> using fallback '{active_uri}'")

    mlflow.set_tracking_uri(active_uri)
    mlflow.set_experiment(experiment_name)
    return active_uri


def save_resolved_config(cfg: DictConfig, output_path: str | Path) -> Path:
    """Save the resolved Hydra configuration YAML alongside run outputs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    return out