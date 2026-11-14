"""Provenance and config helpers shared by every script that writes results."""
import json
import platform
import socket
import subprocess
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.config import Config  # noqa: E402


def _git(*args) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def cpu_model() -> str:
    try:
        for line in subprocess.run(["lscpu"], capture_output=True, text=True).stdout.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def provenance(cfg: Config, **extra) -> dict:
    import mujoco, numpy, qpsolvers
    versions = {"python": platform.python_version(), "mujoco": mujoco.__version__,
                "numpy": numpy.__version__, "qpsolvers": qpsolvers.__version__}
    for mod in ("torch", "stable_baselines3", "gymnasium", "daqp"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "config_digest": cfg.digest(),
        "config": json.loads(cfg.to_json()),
        "versions": versions,
        "host": socket.gethostname(), "machine": platform.machine(), "cpu": cpu_model(),
        "argv": sys.argv,
        **extra,
    }


def config_from_overrides(pairs) -> Config:
    """--set key=value overrides, typed by the Config field they replace."""
    cfg, types = Config(), {f.name: f.type for f in fields(Config)}
    changes = {}
    for pair in pairs or []:
        key, value = pair.split("=", 1)
        current = getattr(cfg, key)
        if isinstance(current, bool):
            changes[key] = value.lower() in ("1", "true", "yes")
        elif isinstance(current, (int, float)):
            changes[key] = type(current)(value)
        elif isinstance(current, tuple):
            changes[key] = tuple(float(x) for x in value.split(","))
        else:
            changes[key] = value
    return replace(cfg, **changes)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
