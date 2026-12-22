"""Phase 1A: Inspect hardware, OS, CUDA, Python, and installed scientific libraries."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=15)
        return out.strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def collect_environment() -> dict:
    info: dict = {
        "os": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "cpu_count_logical": os.cpu_count(),
        "workspace_dir": str(Path.cwd()),
    }

    # Disk space on workspace drive
    usage = shutil.disk_usage(Path.cwd())
    info["disk_workspace_gb"] = {
        "total": round(usage.total / 1e9, 2),
        "used": round(usage.used / 1e9, 2),
        "free": round(usage.free / 1e9, 2),
    }

    # RAM via psutil
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["ram_gb"] = {
            "total": round(vm.total / 1e9, 2),
            "available": round(vm.available / 1e9, 2),
        }
    except Exception:
        pass

    # GPU & CUDA
    info["nvidia_smi_query"] = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version",
            "--format=csv,noheader",
        ]
    )
    info["nvcc_version"] = _run(["nvcc", "--version"])

    # Package versions
    pkgs = {}
    for mod_name in [
        "numpy",
        "scipy",
        "cv2",
        "skimage",
        "torch",
        "numba",
        "qiskit",
        "qiskit_aer",
        "qiskit_ibm_runtime",
        "open3d",
        "plotly",
        "matplotlib",
        "pandas",
        "pynvml",
    ]:
        try:
            mod = __import__(mod_name)
            pkgs[mod_name] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            pkgs[mod_name] = f"NOT INSTALLED ({exc})"
    info["packages"] = pkgs

    try:
        import torch
        info["torch_cuda"] = {
            "available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
            if torch.cuda.is_available()
            else 0.0,
        }
    except Exception as exc:
        info["torch_cuda"] = {"available": False, "error": str(exc)}

    # Check whether local IBM Qiskit credentials file exists (NEVER read or print contents!)
    qiskit_cfg = Path.home() / ".qiskit" / "qiskit-ibm.json"
    info["ibm_credentials_file_present"] = qiskit_cfg.exists()

    return info


def main() -> None:
    env = collect_environment()
    out = Path("outputs/env_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(env, indent=2), encoding="utf-8")
    print(json.dumps(env, indent=2))
    print(f"\nSaved environment report to {out}")


if __name__ == "__main__":
    main()
