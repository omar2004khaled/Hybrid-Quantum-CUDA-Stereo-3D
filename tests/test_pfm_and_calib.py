"""Unit tests for PFM I/O and Middlebury calibration parsing."""

from pathlib import Path
import numpy as np
from stereo_qaoa.datasets.pfm import parse_calib_txt, read_pfm, write_pfm


def test_pfm_roundtrip(tmp_path: Path) -> None:
    arr = np.linspace(0.0, 120.0, 48 * 64, dtype=np.float32).reshape(48, 64)
    arr[0, 0] = np.inf
    p = tmp_path / "test.pfm"
    write_pfm(p, arr)
    loaded, scale = read_pfm(p)
    assert loaded.shape == arr.shape
    assert np.isinf(loaded[0, 0])
    assert np.allclose(loaded[1:], arr[1:], atol=1e-5)
    assert abs(scale - 1.0) < 1e-6


def test_parse_calib_and_depth(tmp_path: Path) -> None:
    txt = """cam0=[4000 0 1000; 0 4000 800; 0 0 1]
cam1=[4000 0 1100; 0 4000 800; 0 0 1]
doffs=100.0
baseline=200.0
width=2000
height=1600
ndisp=240
"""
    p = tmp_path / "calib.txt"
    p.write_text(txt, encoding="utf-8")
    c = parse_calib_txt(p, baseline_unit="mm")
    assert c.fx == 4000.0
    assert c.doffs == 100.0
    assert c.ndisp == 240
    # Z = 0.2m * 4000 / (100 + 100) = 4.0 m
    z = c.disparity_to_depth(np.array([[100.0]], dtype=np.float32))
    assert abs(float(z[0, 0]) - 4.0) < 1e-4

    cs = c.scaled(0.25)
    assert cs.width == 500
    assert cs.fx == 1000.0
    zs = cs.disparity_to_depth(np.array([[25.0]], dtype=np.float32))
    assert abs(float(zs[0, 0]) - 4.0) < 1e-4
