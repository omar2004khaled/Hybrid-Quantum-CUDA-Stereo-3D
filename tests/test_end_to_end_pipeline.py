"""Integration tests verifying preprocessing, unified energy, hybrid pipeline, and 3D point cloud generation."""

from pathlib import Path
import numpy as np

from stereo_qaoa.datasets.pfm import StereoCalibration
from stereo_qaoa.pipeline.classical_cpu import run_cpu_sgbm
from stereo_qaoa.pipeline.classical_cuda import run_cuda_sgm
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.energy import compute_pixel_stereo_energy
from stereo_qaoa.quantum.hybrid_stereo import run_hybrid_stereo_pipeline
from stereo_qaoa.viz.recon_3d import build_3d_reconstruction


def _make_synthetic_stereo_pair(H: int = 96, W: int = 128, disp_fg: int = 14, disp_bg: int = 5):
    rng = np.random.default_rng(2026)
    bg = rng.integers(30, 220, size=(H, W, 3), dtype=np.uint8)
    fg = rng.integers(40, 240, size=(H, W, 3), dtype=np.uint8)
    left = bg.copy()
    right = np.roll(bg, shift=-disp_bg, axis=1)

    # Foreground textured rectangle in center
    y0, y1, x0, x1 = 24, 72, 36, 92
    left[y0:y1, x0:x1] = fg[y0:y1, x0:x1]
    right[y0:y1, x0 - disp_fg : x1 - disp_fg] = fg[y0:y1, x0:x1]

    calib = StereoCalibration(
        cam0=np.array([[250.0, 0.0, W / 2.0], [0.0, 250.0, H / 2.0], [0.0, 0.0, 1.0]]),
        cam1=np.array([[250.0, 0.0, W / 2.0], [0.0, 250.0, H / 2.0], [0.0, 0.0, 1.0]]),
        doffs=0.0,
        baseline=150.0,
        width=W,
        height=H,
        ndisp=32,
        baseline_unit="mm",
    )
    return left, right, calib


def test_end_to_end_cpu_cuda_hybrid_and_3d(tmp_path: Path) -> None:
    left, right, calib = _make_synthetic_stereo_pair()
    D = 32

    cost_vol, _, gpu_ms, _ = compute_cost_volume_cuda(left, right, D)
    assert cost_vol.shape == (96, 128, D) and gpu_ms > 0.0

    r_cpu = run_cpu_sgbm(left, right, D)
    r_cuda = run_cuda_sgm(left, right, D, warmup=False)
    r_hyb = run_hybrid_stereo_pipeline(
        scene_id="synthetic",
        left_bgr=left,
        right_bgr=right,
        num_disp=D,
        solver_mode="qaoa_ideal",
        cost_volume_precomputed=cost_vol,
        cost_gpu_ms_precomputed=gpu_ms,
        grid_rows=5,
        grid_cols=5,
        tile_rows=3,
        tile_cols=3,
        tile_stride_r=2,
        tile_stride_c=2,
        fusion_rounds=1,
        shots=256,
    )

    assert r_hyb.regions_optimized_by_solver == 25
    assert r_hyb.extra["full_image_coverage_pct"] == 100.0

    for disp in (r_cpu.disparity, r_cuda.disparity, r_hyb.refined_disparity):
        en = compute_pixel_stereo_energy(disp, cost_vol, left)
        assert np.isfinite(en.total_energy) and en.total_energy > 0

    st = build_3d_reconstruction(
        scene_id="synthetic",
        method="CUDA",
        left_bgr=left,
        disparity=r_cuda.disparity,
        calib=calib,
        out_dir=tmp_path,
        export_html=False,
    )
    assert st.num_clean_points > 500
    assert Path(st.ply_pointcloud_path).exists()
    assert Path(st.ply_mesh_path).exists()
    assert Path(st.render_image_path).exists()
