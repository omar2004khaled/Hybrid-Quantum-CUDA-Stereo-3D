"""Reproducible downloader for Middlebury 2014 and ETH3D two-view stereo scenes."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

MIDDLEBURY_ZIP_BASE = "https://vision.middlebury.edu/stereo/data/scenes2014/zip"
ETH3D_DATA_BASE = "https://www.eth3d.net/data"

MIDDLEBURY_ATTRIBUTION = (
    "Middlebury Stereo Evaluation 2014 Dataset: D. Scharstein, H. Hirschmuller, "
    "Y. Kitajima, G. Krathwohl, N. Nesic, X. Wang, and P. Westling, "
    "'High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth,' "
    "GCPR 2014. https://vision.middlebury.edu/stereo/data/scenes2014/"
)

ETH3D_ATTRIBUTION = (
    "ETH3D Benchmark (Low-Resolution Two-View Stereo): T. Schops, J. L. Schonberger, "
    "S. Galliani, T. Sattler, K. Schindler, M. Pollefeys, and A. Geiger, "
    "'A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos,' "
    "CVPR 2017. https://www.eth3d.net/"
)


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Download a file with atomic rename and progress reporting."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 0:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "stereo-qaoa-research/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    return dest


def download_middlebury_scenes(
    scenes: Iterable[str],
    raw_dir: Path,
    variant: str = "perfect",
) -> dict[str, Path]:
    """Download and extract Middlebury 2014 scenes (variant: 'perfect' or 'imperfect')."""
    mb_dir = raw_dir / "middlebury2014"
    mb_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for scene in scenes:
        zip_name = f"{scene}-{variant}.zip"
        zip_path = mb_dir / zip_name
        extract_dir = mb_dir / f"{scene}-{variant}"
        if not (extract_dir / "im0.png").exists():
            url = f"{MIDDLEBURY_ZIP_BASE}/{zip_name}"
            print(f"[Middlebury] Downloading {url} ...")
            download_file(url, zip_path)
            print(f"[Middlebury] Extracting {zip_name} ...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(mb_dir)
        if not (extract_dir / "im0.png").exists():
            raise FileNotFoundError(f"Expected {extract_dir / 'im0.png'} after extracting {zip_path}")
        paths[f"{scene}-{variant}"] = extract_dir

    (mb_dir / "ATTRIBUTION.txt").write_text(MIDDLEBURY_ATTRIBUTION + "\n", encoding="utf-8")
    return paths


def download_eth3d_two_view(raw_dir: Path) -> Path:
    """Download and extract ETH3D low-res two-view stereo training images + ground truth."""
    import py7zr

    eth_dir = raw_dir / "eth3d_two_view"
    eth_dir.mkdir(parents=True, exist_ok=True)
    marker = eth_dir / ".extracted_ok"
    if not marker.exists():
        for fname in ("two_view_training.7z", "two_view_training_gt.7z"):
            archive = eth_dir / fname
            url = f"{ETH3D_DATA_BASE}/{fname}"
            print(f"[ETH3D] Downloading {url} ...")
            download_file(url, archive)
            print(f"[ETH3D] Extracting {fname} ...")
            with py7zr.SevenZipFile(archive, mode="r") as z:
                z.extractall(path=eth_dir)
        marker.write_text("ok\n", encoding="utf-8")

    (eth_dir / "ATTRIBUTION.txt").write_text(ETH3D_ATTRIBUTION + "\n", encoding="utf-8")
    return eth_dir
