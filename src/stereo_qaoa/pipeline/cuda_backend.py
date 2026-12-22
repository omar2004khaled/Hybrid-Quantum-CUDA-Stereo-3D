"""Python ctypes wrapper for native CUDA kernels (cuda/build/stereo_cuda.dll) + NVML telemetry."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from stereo_qaoa.datasets.pfm import StereoCalibration

_DLL_CACHE: Optional[ctypes.CDLL] = None
_DLL_DIRS_ADDED: list = []


def _add_cuda_dll_dirs() -> None:
    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.exists():
        for ver_dir in sorted(cuda_root.iterdir(), reverse=True):
            for sub in ("bin", r"bin\x64"):
                cand = ver_dir / sub
                if cand.exists():
                    try:
                        _DLL_DIRS_ADDED.append(os.add_dll_directory(str(cand)))
                    except OSError:
                        pass


def load_cuda_dll(dll_path: Optional[Path] = None) -> ctypes.CDLL:
    """Load the compiled stereo_cuda.dll and configure ctypes argument signatures."""
    global _DLL_CACHE
    if _DLL_CACHE is not None and dll_path is None:
        return _DLL_CACHE

    _add_cuda_dll_dirs()
    if dll_path is None:
        repo_root = Path(__file__).resolve().parents[3]
        dll_path = repo_root / "cuda" / "build" / "stereo_cuda.dll"
    if not dll_path.exists():
        raise FileNotFoundError(
            f"Compiled CUDA DLL not found at {dll_path}. Run cuda/build_cuda.ps1 first."
        )

    lib = ctypes.CDLL(str(dll_path))

    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)

    lib.cuda_get_device_info.argtypes = [
        ctypes.c_char_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        c_sz_p, c_sz_p,
    ]
    lib.cuda_get_device_info.restype = ctypes.c_int

    lib.cuda_compute_cost_volume.argtypes = [
        c_u8_p, c_u8_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
        c_f32_p, c_f32_p,
        c_f32_p, c_sz_p,
    ]
    lib.cuda_compute_cost_volume.restype = ctypes.c_int

    lib.cuda_run_sgm_stereo.argtypes = [
        c_u8_p, c_u8_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float,
        c_f32_p, c_f32_p, c_u8_p,
        c_f32_p, c_f32_p, c_f32_p, c_sz_p,
    ]
    lib.cuda_run_sgm_stereo.restype = ctypes.c_int

    lib.cuda_aggregate_region_costs.argtypes = [
        c_f32_p, c_i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_i32_p, c_f32_p,
    ]
    lib.cuda_aggregate_region_costs.restype = ctypes.c_int

    lib.cuda_guided_refine_disparity.argtypes = [
        c_f32_p, c_u8_p, c_f32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float,
        c_f32_p, c_f32_p,
    ]
    lib.cuda_guided_refine_disparity.restype = ctypes.c_int

    lib.cuda_backproject_3d.argtypes = [
        c_f32_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        c_f32_p, c_f32_p,
    ]
    lib.cuda_backproject_3d.restype = ctypes.c_int

    if dll_path is None or _DLL_CACHE is None:
        _DLL_CACHE = lib
    return lib


@dataclass
class GPUStats:
    device_name: str
    compute_capability: str
    total_vram_mb: float
    free_vram_mb: float


def get_gpu_device_info() -> GPUStats:
    lib = load_cuda_dll()
    name_buf = ctypes.create_string_buffer(256)
    maj = ctypes.c_int(0)
    minor = ctypes.c_int(0)
    tot = ctypes.c_size_t(0)
    free = ctypes.c_size_t(0)
    rc = lib.cuda_get_device_info(
        name_buf, 256, ctypes.byref(maj), ctypes.byref(minor), ctypes.byref(tot), ctypes.byref(free)
    )
    if rc != 0:
        raise RuntimeError(f"cuda_get_device_info failed with code {rc}")
    return GPUStats(
        device_name=name_buf.value.decode("utf-8"),
        compute_capability=f"{maj.value}.{minor.value}",
        total_vram_mb=round(tot.value / (1024 * 1024), 1),
        free_vram_mb=round(free.value / (1024 * 1024), 1),
    )


class NVMLMonitor:
    """Background GPU utilization and VRAM monitor using NVIDIA Management Library (pynvml)."""

    def __init__(self, interval_s: float = 0.015) -> None:
        self.interval_s = interval_s
        self.peak_util_pct: float = 0.0
        self.mean_util_pct: float = 0.0
        self.peak_mem_mb: float = 0.0
        self.samples: int = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._utils: list[float] = []

    def _poll(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            while not self._stop.is_set():
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                self._utils.append(float(util.gpu))
                self.peak_util_pct = max(self.peak_util_pct, float(util.gpu))
                self.peak_mem_mb = max(self.peak_mem_mb, float(mem.used) / (1024 * 1024))
                self.samples += 1
                time.sleep(self.interval_s)
            pynvml.nvmlShutdown()
        except Exception:
            pass

    def __enter__(self) -> "NVMLMonitor":
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._utils:
            self.mean_util_pct = float(np.mean(self._utils))


def compute_cost_volume_cuda(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    num_disp: int,
    lambda_ad: float = 15.0,
    lambda_census: float = 20.0,
    lambda_grad: float = 12.0,
    agg_radius: int = 3,
    sigma_s: float = 3.5,
    sigma_c: float = 18.0,
    compute_right: bool = False,
) -> tuple[np.ndarray, Optional[np.ndarray], float, float]:
    """Compute AD-Census + Gradient cost volume on GPU.

    Returns (cost_L, cost_R_or_None, gpu_kernel_ms, peak_vram_mb).
    """
    lib = load_cuda_dll()
    lb = np.ascontiguousarray(left_bgr, dtype=np.uint8)
    rb = np.ascontiguousarray(right_bgr, dtype=np.uint8)
    H, W = lb.shape[:2]

    cost_L = np.empty((H, W, num_disp), dtype=np.float32)
    cost_R = np.empty((H, W, num_disp), dtype=np.float32) if compute_right else None
    elapsed_ms = ctypes.c_float(0.0)
    peak_bytes = ctypes.c_size_t(0)

    rc = lib.cuda_compute_cost_volume(
        lb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        H, W, num_disp,
        float(lambda_ad), float(lambda_census), float(lambda_grad),
        int(agg_radius), float(sigma_s), float(sigma_c),
        cost_L.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cost_R.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if cost_R is not None else None,
        ctypes.byref(elapsed_ms),
        ctypes.byref(peak_bytes),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_compute_cost_volume failed with CUDA error {rc}")
    return cost_L, cost_R, float(elapsed_ms.value), peak_bytes.value / (1024.0 * 1024.0)


def run_sgm_stereo_cuda(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    num_disp: int,
    lambda_ad: float = 15.0,
    lambda_census: float = 20.0,
    lambda_grad: float = 12.0,
    agg_radius: int = 3,
    sigma_s: float = 3.5,
    sigma_c: float = 18.0,
    sgm_P1: float = 0.08,
    sgm_P2: float = 0.45,
    edge_scale: float = 0.06,
    lrc_thresh: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Run complete GPU-accelerated 8-direction SGM stereo pipeline.

    Returns (disparity, confidence, valid_mask, telemetry_dict).
    """
    lib = load_cuda_dll()
    lb = np.ascontiguousarray(left_bgr, dtype=np.uint8)
    rb = np.ascontiguousarray(right_bgr, dtype=np.uint8)
    H, W = lb.shape[:2]

    disp = np.empty((H, W), dtype=np.float32)
    conf = np.empty((H, W), dtype=np.float32)
    valid = np.empty((H, W), dtype=np.uint8)
    cost_ms = ctypes.c_float(0.0)
    opt_ms = ctypes.c_float(0.0)
    post_ms = ctypes.c_float(0.0)
    peak_bytes = ctypes.c_size_t(0)

    t0 = time.perf_counter()
    with NVMLMonitor() as mon:
        rc = lib.cuda_run_sgm_stereo(
            lb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            rb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            H, W, num_disp,
            float(lambda_ad), float(lambda_census), float(lambda_grad),
            int(agg_radius), float(sigma_s), float(sigma_c),
            float(sgm_P1), float(sgm_P2), float(edge_scale),
            float(lrc_thresh),
            disp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            conf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(cost_ms),
            ctypes.byref(opt_ms),
            ctypes.byref(post_ms),
            ctypes.byref(peak_bytes),
        )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"cuda_run_sgm_stereo failed with CUDA error {rc}")

    telemetry = {
        "wall_ms": wall_ms,
        "gpu_cost_ms": float(cost_ms.value),
        "gpu_opt_ms": float(opt_ms.value),
        "gpu_post_ms": float(post_ms.value),
        "gpu_kernel_total_ms": float(cost_ms.value + opt_ms.value + post_ms.value),
        "peak_alloc_vram_mb": peak_bytes.value / (1024.0 * 1024.0),
        "nvml_peak_util_pct": mon.peak_util_pct,
        "nvml_mean_util_pct": mon.mean_util_pct,
        "nvml_peak_mem_mb": mon.peak_mem_mb,
    }
    return disp, conf, valid, telemetry


def aggregate_region_costs_cuda(
    cost_vol: np.ndarray,
    labels: np.ndarray,
    num_regions: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Aggregate pixel cost volume (H, W, D) into per-region cost profiles (num_regions, D) on GPU."""
    lib = load_cuda_dll()
    vol = np.ascontiguousarray(cost_vol, dtype=np.float32)
    lbl = np.ascontiguousarray(labels, dtype=np.int32)
    H, W, D = vol.shape

    reg_costs = np.empty((num_regions, D), dtype=np.float32)
    reg_counts = np.empty((num_regions,), dtype=np.int32)
    elapsed_ms = ctypes.c_float(0.0)

    rc = lib.cuda_aggregate_region_costs(
        vol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        H, W, D, int(num_regions),
        reg_costs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        reg_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(elapsed_ms),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_aggregate_region_costs failed with CUDA error {rc}")
    return reg_costs, reg_counts, float(elapsed_ms.value)


def guided_refine_disparity_cuda(
    cost_vol: np.ndarray,
    left_bgr: np.ndarray,
    region_disp: np.ndarray,
    half_band: int = 3,
    prior_weight: float = 0.008,
) -> tuple[np.ndarray, float]:
    """Refine a region-level disparity map within [d_region - half_band, d_region + half_band] on GPU."""
    lib = load_cuda_dll()
    vol = np.ascontiguousarray(cost_vol, dtype=np.float32)
    lb = np.ascontiguousarray(left_bgr, dtype=np.uint8)
    rd = np.ascontiguousarray(region_disp, dtype=np.float32)
    H, W, D = vol.shape

    out = np.empty((H, W), dtype=np.float32)
    elapsed_ms = ctypes.c_float(0.0)

    rc = lib.cuda_guided_refine_disparity(
        vol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        lb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        H, W, D, int(half_band), float(prior_weight),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(elapsed_ms),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_guided_refine_disparity failed with CUDA error {rc}")
    return out, float(elapsed_ms.value)


def backproject_3d_cuda(
    disp: np.ndarray,
    calib: StereoCalibration,
    min_disp: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Back-project disparity map (H, W) into 3D coordinates (H, W, 3) in meters on GPU."""
    lib = load_cuda_dll()
    d_arr = np.ascontiguousarray(disp, dtype=np.float32)
    H, W = d_arr.shape
    xyz = np.empty((H, W, 3), dtype=np.float32)
    elapsed_ms = ctypes.c_float(0.0)
    baseline_m = calib.baseline / 1000.0 if calib.baseline_unit == "mm" else calib.baseline

    rc = lib.cuda_backproject_3d(
        d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        H, W,
        float(calib.fx), float(calib.fy), float(calib.cx0), float(calib.cy0),
        float(baseline_m), float(calib.doffs), float(min_disp),
        xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(elapsed_ms),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_backproject_3d failed with CUDA error {rc}")
    return xyz, float(elapsed_ms.value)
