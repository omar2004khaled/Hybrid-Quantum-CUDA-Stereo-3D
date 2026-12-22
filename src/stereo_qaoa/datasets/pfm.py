"""Exact Portable FloatMap (.pfm) I/O and Middlebury/ETH3D calib.txt parser."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class StereoCalibration:
    """Stereo camera calibration parameters (Middlebury 2014 / ETH3D format)."""

    cam0: np.ndarray  # (3, 3) left camera intrinsic matrix
    cam1: np.ndarray  # (3, 3) right camera intrinsic matrix
    doffs: float  # x-difference of principal points (cx1 - cx0) in pixels
    baseline: float  # baseline in mm (Middlebury) or meters (ETH3D)
    width: int
    height: int
    ndisp: int
    isint: int = 0
    vmin: Optional[float] = None
    vmax: Optional[float] = None
    dyavg: Optional[float] = None
    dymax: Optional[float] = None
    baseline_unit: str = "mm"

    @property
    def fx(self) -> float:
        return float(self.cam0[0, 0])

    @property
    def fy(self) -> float:
        return float(self.cam0[1, 1])

    @property
    def cx0(self) -> float:
        return float(self.cam0[0, 2])

    @property
    def cy0(self) -> float:
        return float(self.cam0[1, 2])

    @property
    def cx1(self) -> float:
        return float(self.cam1[0, 2])

    def scaled(self, scale: float) -> "StereoCalibration":
        """Return calibration rescaled for a downsampled image pair by factor `scale`."""
        cam0_s = self.cam0.copy()
        cam1_s = self.cam1.copy()
        cam0_s[0, 0] *= scale
        cam0_s[1, 1] *= scale
        cam0_s[0, 2] *= scale
        cam0_s[1, 2] *= scale
        cam1_s[0, 0] *= scale
        cam1_s[1, 1] *= scale
        cam1_s[0, 2] *= scale
        cam1_s[1, 2] *= scale
        return StereoCalibration(
            cam0=cam0_s,
            cam1=cam1_s,
            doffs=self.doffs * scale,
            baseline=self.baseline,
            width=int(round(self.width * scale)),
            height=int(round(self.height * scale)),
            ndisp=max(16, int(round(self.ndisp * scale))),
            isint=self.isint,
            vmin=self.vmin * scale if self.vmin is not None else None,
            vmax=self.vmax * scale if self.vmax is not None else None,
            dyavg=self.dyavg * scale if self.dyavg is not None else None,
            dymax=self.dymax * scale if self.dymax is not None else None,
            baseline_unit=self.baseline_unit,
        )

    def disparity_to_depth(self, disparity: np.ndarray, min_disp: float = 0.5) -> np.ndarray:
        """Convert disparity (px) to depth Z in meters.

        Middlebury formula: Z = baseline * f / (d + doffs).
        Converts mm to meters when baseline_unit == 'mm'.
        Invalid disparities (<= min_disp or non-finite) return NaN.
        """
        disp = np.asarray(disparity, dtype=np.float64)
        denom = disp + self.doffs
        valid = np.isfinite(disp) & (disp > min_disp) & (denom > min_disp)
        depth = np.full(disp.shape, np.nan, dtype=np.float64)
        baseline_m = self.baseline / 1000.0 if self.baseline_unit == "mm" else self.baseline
        depth[valid] = (baseline_m * self.fx) / denom[valid]
        return depth.astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "cam0": self.cam0.tolist(),
            "cam1": self.cam1.tolist(),
            "doffs": self.doffs,
            "baseline": self.baseline,
            "baseline_unit": self.baseline_unit,
            "width": self.width,
            "height": self.height,
            "ndisp": self.ndisp,
            "vmin": self.vmin,
            "vmax": self.vmax,
            "dyavg": self.dyavg,
            "dymax": self.dymax,
        }


def read_pfm(path: str | Path) -> tuple[np.ndarray, float]:
    """Read a binary .pfm file into a float32 numpy array (origin at top-left)."""
    path = Path(path)
    with path.open("rb") as f:
        header = f.readline().decode("ascii").rstrip()
        if header == "PF":
            color = True
        elif header == "Pf":
            color = False
        else:
            raise ValueError(f"Not a valid PFM file: {path} (header={header!r})")

        dim_line = f.readline().decode("ascii").strip()
        match = re.match(r"^(\d+)\s+(\d+)$", dim_line)
        if not match:
            raise ValueError(f"Malformed PFM dimensions in {path}: {dim_line!r}")
        width, height = int(match.group(1)), int(match.group(2))

        scale_line = f.readline().decode("ascii").strip()
        scale = float(scale_line)
        endian = "<" if scale < 0 else ">"
        scale = abs(scale)

        data = np.fromfile(f, dtype=f"{endian}f4")

    shape = (height, width, 3) if color else (height, width)
    expected = int(np.prod(shape))
    if data.size != expected:
        raise ValueError(f"PFM size mismatch in {path}: got {data.size}, expected {expected}")

    arr = np.reshape(data, shape)
    # PFM stores rows bottom-to-top; flip vertically to standard image coordinates
    arr = np.flipud(arr).astype(np.float32, copy=True)
    return arr, scale


def write_pfm(path: str | Path, image: np.ndarray, scale: float = 1.0) -> None:
    """Write a float32 numpy array (H, W) or (H, W, 3) to a .pfm file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 3:
        color = True
    elif arr.ndim == 2:
        color = False
    else:
        raise ValueError(f"PFM requires 2D or 3-channel 3D array, got shape {arr.shape}")

    arr = np.flipud(arr)
    height, width = arr.shape[:2]
    endian_scale = -abs(scale) if arr.dtype.byteorder in ("<", "=") else abs(scale)
    with path.open("wb") as f:
        f.write(b"PF\n" if color else b"Pf\n")
        f.write(f"{width} {height}\n".encode("ascii"))
        f.write(f"{endian_scale}\n".encode("ascii"))
        arr.astype("<f4").tofile(f)


def _parse_matrix(val: str) -> np.ndarray:
    """Parse Middlebury bracketed matrix string like '[3997.684 0 1176.728; 0 3997.684 1011.728; 0 0 1]'."""
    inner = val.strip().lstrip("[").rstrip("]")
    rows = []
    for row_str in inner.split(";"):
        nums = [float(x) for x in row_str.strip().split()]
        if nums:
            rows.append(nums)
    return np.array(rows, dtype=np.float64)


def parse_calib_txt(path: str | Path, baseline_unit: str = "mm") -> StereoCalibration:
    """Parse a Middlebury 2014 or ETH3D calib.txt file."""
    path = Path(path)
    kv: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()

    cam0 = _parse_matrix(kv["cam0"])
    cam1 = _parse_matrix(kv["cam1"])
    return StereoCalibration(
        cam0=cam0,
        cam1=cam1,
        doffs=float(kv.get("doffs", 0.0)),
        baseline=float(kv["baseline"]),
        width=int(float(kv["width"])),
        height=int(float(kv["height"])),
        ndisp=int(float(kv.get("ndisp", 128))),
        isint=int(float(kv.get("isint", 0))),
        vmin=float(kv["vmin"]) if "vmin" in kv else None,
        vmax=float(kv["vmax"]) if "vmax" in kv else None,
        dyavg=float(kv["dyavg"]) if "dyavg" in kv else None,
        dymax=float(kv["dymax"]) if "dymax" in kv else None,
        baseline_unit=baseline_unit,
    )
