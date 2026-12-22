"""Common stereo preprocessing pipeline: loading, calibration, rectification, epipolar validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from stereo_qaoa.datasets.pfm import StereoCalibration, parse_calib_txt, read_pfm
from stereo_qaoa.datasets.selection import measure_epipolar_alignment


@dataclass
class StereoSceneData:
    scene_id: str
    dataset: str
    left_orig: np.ndarray      # BGR uint8 at working resolution (before rectification)
    right_orig: np.ndarray     # BGR uint8 at working resolution (before rectification)
    left_rect: np.ndarray      # BGR uint8 rectified
    right_rect: np.ndarray     # BGR uint8 rectified
    disp_gt: Optional[np.ndarray]  # float32 (H, W) scaled to working resolution (NaN where invalid)
    calib: StereoCalibration   # scaled to working resolution
    scale: float
    num_disp: int              # discrete disparity search range D (multiple of 16)
    was_rectified_now: bool
    epipolar_before_dy: float
    epipolar_after_dy: float
    epipolar_matches: int


def resize_disparity_gt(disp_gt: np.ndarray, new_w: int, new_h: int, scale: float) -> np.ndarray:
    """Downsample ground-truth disparity preserving sharp discontinuities & invalid NaN masks."""
    valid = np.isfinite(disp_gt) & (disp_gt > 0)
    # Nearest-neighbor prevents blending foreground & background depths at edges
    d_clean = np.where(valid, disp_gt * scale, 0.0).astype(np.float32)
    m_u8 = valid.astype(np.uint8) * 255
    d_res = cv2.resize(d_clean, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    m_res = cv2.resize(m_u8, (new_w, new_h), interpolation=cv2.INTER_NEAREST) > 127
    return np.where(m_res & (d_res > 0), d_res, np.nan).astype(np.float32)


def rectify_uncalibrated_pair(
    left_bgr: np.ndarray, right_bgr: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Perform uncalibrated epipolar rectification (Hartley algorithm) using SIFT + RANSAC F-matrix.

    Returns (left_rect, right_rect, H1, H2, dy_before_median, dy_after_median).
    """
    dy_before, _, _ = measure_epipolar_alignment(left_bgr, right_bgr)
    lg = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    rg = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=4000)
    kp1, des1 = sift.detectAndCompute(lg, None)
    kp2, des2 = sift.detectAndCompute(rg, None)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)

    pts1, pts2 = [], []
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < 0.70 * pair[1].distance:
            pts1.append(kp1[pair[0].queryIdx].pt)
            pts2.append(kp2[pair[0].trainIdx].pt)

    pts1_arr = np.array(pts1, dtype=np.float64)
    pts2_arr = np.array(pts2, dtype=np.float64)
    F, mask = cv2.findFundamentalMat(pts1_arr, pts2_arr, cv2.FM_RANSAC, 1.0, 0.999)
    inliers1 = pts1_arr[mask.ravel() == 1]
    inliers2 = pts2_arr[mask.ravel() == 1]

    H, W = left_bgr.shape[:2]
    ok, H1, H2 = cv2.stereoRectifyUncalibrated(inliers1, inliers2, F, imgSize=(W, H))
    if not ok:
        raise RuntimeError("cv2.stereoRectifyUncalibrated failed")

    left_rect = cv2.warpPerspective(left_bgr, H1, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    right_rect = cv2.warpPerspective(right_bgr, H2, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dy_after, _, _ = measure_epipolar_alignment(left_rect, right_rect)
    return left_rect, right_rect, H1, H2, dy_before, dy_after


def load_and_preprocess_scene(
    scene_id: str,
    dataset: str,
    scene_dir: Path,
    target_width: int = 720,
    left_name: str = "im0.png",
    right_name: str = "im1.png",
    disp_name: str = "disp0.pfm",
    calib_name: str = "calib.txt",
    baseline_unit: str = "mm",
    rectify_if_dy_above: float = 0.6,
) -> StereoSceneData:
    """Load stereo pair + calibration + GT, rescale cleanly, validate/perform rectification."""
    left_full = cv2.imread(str(scene_dir / left_name), cv2.IMREAD_COLOR)
    right_full = cv2.imread(str(scene_dir / right_name), cv2.IMREAD_COLOR)
    if left_full is None or right_full is None:
        raise FileNotFoundError(f"Missing stereo images in {scene_dir}")

    calib_full = parse_calib_txt(scene_dir / calib_name, baseline_unit=baseline_unit)
    h0, w0 = left_full.shape[:2]
    scale = min(1.0, float(target_width) / float(w0))
    new_w = int(round(w0 * scale))
    new_h = int(round(h0 * scale))
    # Ensure exact consistent scale factor
    scale_eff = new_w / float(w0)

    if scale_eff < 0.999:
        left_orig = cv2.resize(left_full, (new_w, new_h), interpolation=cv2.INTER_AREA)
        right_orig = cv2.resize(right_full, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        left_orig = left_full.copy()
        right_orig = right_full.copy()

    calib = calib_full.scaled(scale_eff)
    calib.width = new_w
    calib.height = new_h

    disp_gt = None
    gt_path = scene_dir / disp_name
    if gt_path.exists():
        gt_raw, _ = read_pfm(gt_path)
        disp_gt = resize_disparity_gt(gt_raw, new_w, new_h, scale_eff)

    # Check epipolar alignment
    dy_before, _, n_matches = measure_epipolar_alignment(left_orig, right_orig)
    was_rectified_now = False
    if np.isfinite(dy_before) and dy_before > rectify_if_dy_above:
        left_rect, right_rect, _, _, _, dy_after = rectify_uncalibrated_pair(left_orig, right_orig)
        if np.isfinite(dy_after) and dy_after < dy_before:
            was_rectified_now = True
        else:
            left_rect, right_rect, dy_after = left_orig.copy(), right_orig.copy(), dy_before
    else:
        left_rect, right_rect, dy_after = left_orig.copy(), right_orig.copy(), dy_before

    # Round disparity search range up to nearest multiple of 16 (and cap at 240 for GPU shared memory)
    raw_ndisp = calib.ndisp
    if disp_gt is not None and np.isfinite(disp_gt).any():
        gt_max = float(np.nanpercentile(disp_gt, 99.7))
        raw_ndisp = max(raw_ndisp, int(np.ceil(gt_max)) + 4)
    num_disp = int(((raw_ndisp + 15) // 16) * 16)
    num_disp = int(min(max(num_disp, 48), 240))

    return StereoSceneData(
        scene_id=scene_id,
        dataset=dataset,
        left_orig=left_orig,
        right_orig=right_orig,
        left_rect=left_rect,
        right_rect=right_rect,
        disp_gt=disp_gt,
        calib=calib,
        scale=scale_eff,
        num_disp=num_disp,
        was_rectified_now=was_rectified_now,
        epipolar_before_dy=float(dy_before),
        epipolar_after_dy=float(dy_after),
        epipolar_matches=n_matches,
    )
