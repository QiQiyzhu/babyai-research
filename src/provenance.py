"""Provenance helpers: commit, environment, hardware, data hashes.

Every run writes one `manifest.json` built from these functions.  The goal is
that a reader can answer, from the archive alone:

  * which code produced the numbers (commit + src tree hash + dirty flag),
  * which Python/torch/minigrid/etc. versions were used,
  * which machine and device (CPU model, GPU, driver, CUDA, cuDNN) ran it,
  * which data files, splits and evaluation seed lists were used (sha256),
  * which exact command and resolved configuration were run.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_tree(src_dir: Path):
    """Hash all *.py files in a directory (name + content), order-independent."""
    h = hashlib.sha256()
    for path in sorted(Path(src_dir).glob("*.py")):
        h.update(path.name.encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def command_line():
    return " ".join(shlex.quote(x) for x in sys.argv)


def git_info(root):
    def run(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=root, text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            return None

    commit = run("rev-parse", "HEAD")
    # Only tracked modifications matter for "is this commit the code that ran".
    # New results directories are expected to be untracked while a run writes.
    dirty = run("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "commit_short": commit[:12] if commit else None,
        "dirty_tracked": bool(dirty),
        "status_tracked": dirty or "",
    }


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _ram_gb():
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 ** 2, 2)
    except OSError:
        pass
    return None


def versions(extra=("matplotlib", "pandas", "PyYAML", "imageio", "pygame-ce")):
    out = {
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "executable": sys.executable,
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
    }
    for name in ("torch", "torchvision", "numpy", "gymnasium", "minigrid", *extra):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    try:
        import torch
        out["torch_cuda_build"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version()
    except Exception:
        pass
    return out


def gpu_info():
    try:
        import torch
    except Exception:
        return {"available": False, "reason": "torch not importable"}
    if not torch.cuda.is_available():
        return {"available": False, "reason": "torch.cuda.is_available() is False"}
    props = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
    except Exception:
        driver = None
    return {
        "available": True,
        "name": props.name,
        "total_memory_gb": round(props.total_memory / 1024 ** 3, 2),
        "capability": f"{props.major}.{props.minor}",
        "driver": driver,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


def hardware():
    usage = None
    try:
        usage = os.statvfs(str(Path.home())).f_bavail * os.statvfs(str(Path.home())).f_frsize
        usage = round(usage / 1024 ** 3, 1)
    except OSError:
        pass
    return {
        "os": platform.platform(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "cpu": _cpu_model(),
        "logical_cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "free_disk_gb_home": usage,
        "gpu": gpu_info(),
    }


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False)
        fh.write("\n")
    return path


def file_record(path):
    path = Path(path)
    return {
        "path": str(path),
        "sha256": sha256_file(path) if path.exists() else None,
        "bytes": path.stat().st_size if path.exists() else None,
    }
