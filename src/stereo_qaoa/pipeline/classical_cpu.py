"""Approach A: Classical CPU Stereo Baselines (OpenCV StereoSGBM + CPU AD-Census reference)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class StereoRunResult:
    method: str
    disparity: np.ndarray          # float32 (H, W)
    valid_mask: np.ndarray         # uint8 (H, W) 1=valid, 0=occluded/filled
    timings_ms: dict[str, float]   # separated preprocess / cost / optimization / comm / postprocess / total
    extra: dict


def _fill_occlusions_background_cpu(disp: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Horizontal background-disparity occlusion fill matching CUDA kernel semantics."""
    H, W = disp.shape
    out = disp.copy()
    for y in range(H):
        row_v = valid_mask[y]
        if row_v.all():
            continue
        row_d = disp[y]
        valid_xs = np.flatnonzero(row_v)
        if valid_xs.size == 0:
            continue
        # Nearest left valid and right valid for every invalid pixel
        inv_xs = np.flatnonzero(~row_v)
        idx_r = np.searchsorted(valid_xs, inv_xs)
        for x, ir in zip(inv_xs, idx_r):
            dl = row_d[valid_xs[ir - 1]] if ir > 0 else np.inf
            dr = row_d[valid_xs[ir]] if ir < valid_xs.size else np.inf
            val = min(dl, dr)
            if np.isfinite(val):
                out[y, x] = val
    return out


def run_cpu_sgbm(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    num_disp: int,
    block_size: int = 5,
    uniqueness_ratio: int = 10,
    speckle_window_size: int = 100,
    speckle_range: int = 2,
    disp12_max_diff: int = 2,
    p1_mult: int = 8,
    p2_mult: int = 32,
) -> StereoRunResult:
    """Run classical CPU OpenCV StereoSGBM with LRC occlusion fill & median smoothing."""
    t_total0 = time.perf_counter()

    # Preprocessing (BGR -> Gray / ensure contiguous)
    t0 = time.perf_counter()
    left_g = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_g = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    t_pre = (time.perf_counter() - t0) * 1000.0

    # Optimization (OpenCV StereoSGBM 8-direction 3-way on CPU)
    t0 = time.perf_counter()
    channels = 3
    p1 = p1_mult * channels * block_size * block_size
    p2 = p2_mult * channels * block_size * block_size
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=p1,
        P2=p2,
        disp12MaxDiff=disp12_max_diff,
        preFilterCap=63,
        uniquenessRatio=uniqueness_ratio,
        speckleWindowSize=speckle_window_size,
        speckleRange=speckle_range,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp_raw_16 = matcher.compute(left_bgr, right_bgr)
    disp_raw = disp_raw_16.astype(np.float32) / 16.0
    t_opt = (time.perf_counter() - t0) * 1000.0

    # Postprocessing: invalid mask + background fill + gentle median filter
    t0 = time.perf_counter()
    valid_mask = ((disp_raw > 0.5) & (disp_raw < num_disp - 0.5)).astype(np.uint8)
    disp_filled = _fill_occlusions_background_cpu(disp_raw, valid_mask)
    disp_filled = np.clip(disp_filled, 0.0, float(num_disp - 1))
    disp_clean = cv2.medianBlur(disp_filled.astype(np.float32), 3)
    # Keep border consistent
    t_post = (time.perf_counter() - t0) * 1000.0
    t_total = (time.perf_counter() - t_total0) * 1000.0

    return StereoRunResult(
        method="CPU_StereoSGBM",
        disparity=disp_clean.astype(np.float32),
        valid_mask=valid_mask,
        timings_ms={
            "preprocess_ms": round(t_pre, 3),
            "cost_ms": 0.0,  # fused inside StereoSGBM
            "optimization_ms": round(t_opt, 3),
            "communication_ms": 0.0,
            "postprocess_ms": round(t_post, 3),
            "total_ms": round(t_total, 3),
        },
        extra={
            "block_size": block_size,
            "num_disp": num_disp,
            "valid_lrc_pct": round(float(valid_mask.mean() * 100.0), 2),
        },
    )


def compute_cost_volume_cpu_reference(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    num_disp: int,
    lambda_ad: float = 15.0,
    lambda_census: float = 20.0,
    lambda_grad: float = 12.0,
    agg_radius: int = 3,
    sigma_s: float = 3.5,
    sigma_c: float = 18.0,
) -> tuple[np.ndarray, float]:
    """Pure CPU (NumPy/OpenCV) implementation of the exact AD-Census + Gradient cost volume.

    Used for:
      (1) Unit-testing numerical equivalence against cuda_compute_cost_volume, and
      (2) Benchmarking genuine CPU vs CUDA speedup on identical cost volume computation!
    """
    t0 = time.perf_counter()
    H, W = left_bgr.shape[:2]
    lg = (
        np.float32(0.114) * left_bgr[:, :, 0].astype(np.float32)
        + np.float32(0.587) * left_bgr[:, :, 1].astype(np.float32)
        + np.float32(0.299) * left_bgr[:, :, 2].astype(np.float32)
    )
    rg = (
        np.float32(0.114) * right_bgr[:, :, 0].astype(np.float32)
        + np.float32(0.587) * right_bgr[:, :, 1].astype(np.float32)
        + np.float32(0.299) * right_bgr[:, :, 2].astype(np.float32)
    )

    lgx = cv2.Sobel(lg, cv2.CV_32F, 1, 0, ksize=3, scale=0.25, borderType=cv2.BORDER_REPLICATE)
    rgx = cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3, scale=0.25, borderType=cv2.BORDER_REPLICATE)

    def _census_9x7(gray: np.ndarray) -> np.ndarray:
        padded = np.pad(gray, ((3, 3), (4, 4)), mode="edge")
        bits = np.zeros((H, W), dtype=np.uint64)
        bit = 0
        for dy in range(-3, 4):
            for dx in range(-4, 5):
                if dx == 0 and dy == 0:
                    continue
                nb = padded[3 + dy : 3 + dy + H, 4 + dx : 4 + dx + W]
                bits |= (nb < gray).astype(np.uint64) << np.uint64(bit)
                bit += 1
        return bits

    lc = _census_9x7(lg)
    rc = _census_9x7(rg)

    lb_f = left_bgr.astype(np.float32)
    rb_f = right_bgr.astype(np.float32)
    cost = np.full((H, W, num_disp), 0.85, dtype=np.float32)

    # Precomputed popcount LUT for 16-bit chunks
    lut16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)

    for d in range(num_disp):
        if d == 0:
            ad = np.abs(lb_f - rb_f).mean(axis=2)
            xor = lc ^ rc
            gd = np.abs(lgx - rgx)
            sl = slice(0, W)
        else:
            ad = np.abs(lb_f[:, d:, :] - rb_f[:, :-d, :]).mean(axis=2)
            xor = lc[:, d:] ^ rc[:, :-d]
            gd = np.abs(lgx[:, d:] - rgx[:, :-d])
            sl = slice(d, W)

        hd = (
            lut16[xor & np.uint64(0xFFFF)].astype(np.float32)
            + lut16[(xor >> np.uint64(16)) & np.uint64(0xFFFF)].astype(np.float32)
            + lut16[(xor >> np.uint64(32)) & np.uint64(0xFFFF)].astype(np.float32)
            + lut16[(xor >> np.uint64(48)) & np.uint64(0xFFFF)].astype(np.float32)
        )
        cad = 1.0 - np.exp(-ad / lambda_ad)
        ccen = 1.0 - np.exp(-hd / lambda_census)
        cgrad = 1.0 - np.exp(-gd / lambda_grad)
        cost[:, sl, d] = (cad + ccen + 0.5 * cgrad) / 2.5

    # Separable bilateral aggregation (exact match with CUDA kernel)
    if agg_radius > 0:
        inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s)
        inv_2c2 = 1.0 / (2.0 * sigma_c * sigma_c)
        # Horizontal pass
        num = np.zeros_like(cost)
        den = np.zeros((H, W), dtype=np.float32)
        for dx in range(-agg_radius, agg_radius + 1):
            sw = np.exp(-(dx * dx) * inv_2s2)
            if dx == 0:
                num += sw * cost
                den += sw
            elif dx > 0:
                c2 = np.sum((lb_f[:, :-dx, :] - lb_f[:, dx:, :]) ** 2, axis=2)
                w = sw * np.exp(-c2 * inv_2c2)
                num[:, :-dx, :] += w[:, :, None] * cost[:, dx:, :]
                den[:, :-dx] += w
            else:
                k = -dx
                c2 = np.sum((lb_f[:, k:, :] - lb_f[:, :-k, :]) ** 2, axis=2)
                w = sw * np.exp(-c2 * inv_2c2)
                num[:, k:, :] += w[:, :, None] * cost[:, :-k, :]
                den[:, k:] += w
        cost_h = num / np.maximum(den[:, :, None], 1e-6)

        # Vertical pass
        num.fill(0.0)
        den.fill(0.0)
        for dy in range(-agg_radius, agg_radius + 1):
            sw = np.exp(-(dy * dy) * inv_2s2)
            if dy == 0:
                num += sw * cost_h
                den += sw
            elif dy > 0:
                c2 = np.sum((lb_f[:-dy, :, :] - lb_f[dy:, :, :]) ** 2, axis=2)
                w = sw * np.exp(-c2 * inv_2c2)
                num[:-dy, :, :] += w[:, :, None] * cost_h[dy:, :, :]
                den[:-dy, :] += w
            else:
                k = -dy
                c2 = np.sum((lb_f[k:, :, :] - lb_f[:-k, :, :]) ** 2, axis=2)
                w = sw * np.exp(-c2 * inv_2c2)
                num[k:, :, :] += w[:, :, None] * cost_h[:-k, :, :]
                den[k:, :] += w
        cost = num / np.maximum(den[:, :, None], 1e-6)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return cost.astype(np.float32), elapsed_ms
