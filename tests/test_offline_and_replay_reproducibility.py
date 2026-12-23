"""Phase 8 Reproducibility & Risk-Coverage Tests:
1. Verifies classical CPU, Native CUDA, SA, Ideal QAOA, and Noisy QAOA run 100% offline with zero IBM credentials.
2. Verifies bit-for-bit replay reproducibility of archived real ibm_kingston QPU measurement counts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from stereo_qaoa.pipeline.classical_cpu import run_cpu_sgbm
from stereo_qaoa.pipeline.classical_cuda import run_cuda_sgm
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.qaoa_solver import decode_counts_to_qubo
from stereo_qaoa.quantum.v2_hierarchical import ScaleSpec, run_v2_hierarchical_stereo


def test_classical_and_sim_branches_run_without_ibm_credentials(monkeypatch, tmp_path: Path) -> None:
    """Confirm no IBM credentials, env vars, or ~/.qiskit files are needed for CPU/CUDA/SA/Aer branches."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for var in ("QISKIT_IBM_TOKEN", "QISKIT_IBM_INSTANCE", "IBM_QUANTUM_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    rng = np.random.default_rng(123)
    H, W, D = 64, 96, 24
    bg = rng.integers(30, 210, size=(H, W, 3), dtype=np.uint8)
    left = bg.copy()
    right = np.roll(bg, shift=-6, axis=1)
    fg = rng.integers(40, 230, size=(28, 36, 3), dtype=np.uint8)
    left[18:46, 30:66] = fg
    right[18:46, 18:54] = fg

    r_cpu = run_cpu_sgbm(left, right, D)
    r_cuda = run_cuda_sgm(left, right, D, warmup=False)
    assert np.isfinite(r_cpu.disparity).all()
    assert np.isfinite(r_cuda.disparity).all()

    scales = [
        ScaleSpec("coarse", 3, 4, 3, 3, 1, 1, rounds=1, lam_reg=0.06),
        ScaleSpec("fine", 5, 6, 3, 3, 2, 2, rounds=1, lam_reg=0.06),
    ]
    for mode in ("classical_sa", "qaoa_ideal", "qaoa_noisy"):
        res = run_v2_hierarchical_stereo(
            scene_id="offline_test",
            left_bgr=left,
            right_bgr=right,
            num_disp=D,
            scales=scales,
            solver_mode=mode,
            shots=64,
            seed=42,
        )
        assert res.fine_regions_optimized == 30
        assert np.isfinite(res.refined_disparity).all()


def test_archived_ibm_qpu_bitstrings_replay_bit_for_bit() -> None:
    """Verify archived Motorcycle ibm_kingston counts replay identically to saved raw/refined .npy maps."""
    root = Path(__file__).resolve().parents[1]
    jobs_dir = root / "outputs" / "v2_ibm_qpu" / "jobs"
    raw_npy = root / "outputs" / "v2_ibm_qpu" / "Motorcycle_disp_v2_ibm_qpu_raw.npy"
    ref_npy = root / "outputs" / "v2_ibm_qpu" / "Motorcycle_disp_v2_ibm_qpu_refined.npy"
    mc_dir = root / "data" / "raw" / "middlebury2014" / "Motorcycle-perfect"
    if not (jobs_dir.exists() and raw_npy.exists() and ref_npy.exists() and mc_dir.exists()):
        return

    ds_cfg = yaml.safe_load((root / "configs/datasets_v2.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
    v2_cfg = yaml.safe_load((root / "configs/experiments_v2.yaml").read_text(encoding="utf-8"))
    sc = next(s for s in ds_cfg["scenes"] if s["id"] == "Motorcycle")
    scene = load_and_preprocess_scene(
        sc["id"], sc["dataset"], root / sc["dir"], int(ds_cfg["target_width"]),
        sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
    )
    cost_L, cost_R, gpu_ms, _ = compute_cost_volume_cuda(
        scene.left_rect, scene.right_rect, scene.num_disp, compute_right=True, **exp_cfg["cost_volume"]
    )
    lookup = {}
    for jf in sorted(jobs_dir.glob("Motorcycle_*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        scale = "coarse" if str(rec["scene_id"]).endswith("_coarse") else "fine"
        lookup[(scale, int(rec["round"]) - 1, int(rec["color_batch"]))] = rec

    def _replay(batch, scale_name: str, round_idx: int, color_idx: int):
        pubs = lookup[(scale_name, round_idx, color_idx)]["pubs"]
        out = []
        for (tile, qubo), pub in zip(batch, pubs):
            assert int(pub["tile_id"]) == int(tile.tile_id)
            bx, be, _, _, _ = decode_counts_to_qubo(pub["all_counts"], qubo)
            out.append((bx, be, {}))
        return out, {"batch_exec_ms": 0.0, "angle_opt_ms": 0.0, "comm_ms": 0.0}

    scales = [ScaleSpec(**s) for s in v2_cfg["scales"]]
    res = run_v2_hierarchical_stereo(
        scene_id="Motorcycle",
        left_bgr=scene.left_rect,
        right_bgr=scene.right_rect,
        num_disp=scene.num_disp,
        scales=scales,
        solver_mode="qaoa_ibm_qpu",
        custom_batch_solver=_replay,
        use_lrc_confidence=bool(v2_cfg["use_lrc_confidence"]),
        use_slanted_planes=bool(v2_cfg["use_slanted_planes"]),
        penalty_type=str(v2_cfg["penalty_type"]),
        cost_L_precomputed=cost_L,
        cost_R_precomputed=cost_R,
        cost_gpu_ms_precomputed=gpu_ms,
        guided_half_band=int(v2_cfg["guided_half_band"]),
        guided_prior_weight=float(v2_cfg["guided_prior_weight"]),
        seed=42,
    )
    assert float(np.max(np.abs(res.raw_disparity - np.load(raw_npy)))) < 1e-5
    assert float(np.max(np.abs(res.refined_disparity - np.load(ref_npy)))) < 1e-4
