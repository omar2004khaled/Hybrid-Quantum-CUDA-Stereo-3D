"""Phase 4: Run validated CPU, Native CUDA, v2 Classical SA, v2 Ideal QAOA, and v2 Noisy QAOA
across all 4 selected Middlebury 2014 stereo scenes (Motorcycle, Playtable, Piano, Adirondack).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.evaluation.metrics_v2 import evaluate_disparity_extended
from stereo_qaoa.pipeline.classical_cpu import run_cpu_sgbm
from stereo_qaoa.pipeline.classical_cuda import run_cuda_sgm
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.v2_hierarchical import ScaleSpec, run_v2_hierarchical_stereo


def load_scales_from_cfg(v2_cfg: dict) -> list[ScaleSpec]:
    return [ScaleSpec(**s) for s in v2_cfg["scales"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 v2 classical + simulator validation across selected scenes.")
    parser.add_argument("--scenes", nargs="+", default=None, help="Subset of scene IDs (default: all in datasets_v2.yaml).")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((root / "configs/datasets_v2.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
    v2_cfg = yaml.safe_load((root / "configs/experiments_v2.yaml").read_text(encoding="utf-8"))

    out_dir = root / "outputs/v2_sim"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "v2_sim_summary.json"
    summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {"v2_config": v2_cfg, "scenes": {}}
    summary["v2_config"] = v2_cfg

    scales = load_scales_from_cfg(v2_cfg)
    cv_p = exp_cfg["cost_volume"]
    en_p = exp_cfg["energy"]
    cpu_p = exp_cfg["cpu_sgbm"]
    cuda_p = exp_cfg["cuda_sgm"]
    target_w = int(ds_cfg["target_width"])

    target_scenes = [s for s in ds_cfg["scenes"] if args.scenes is None or s["id"] in args.scenes]

    for idx, sc in enumerate(target_scenes):
        sid = sc["id"]
        print(f"\n================ Phase 4 Scene: {sid} ================")
        scene = load_and_preprocess_scene(
            sid, sc["dataset"], root / sc["dir"], target_w,
            sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
        )
        cost_L, cost_R, gpu_cost_ms, _ = compute_cost_volume_cuda(
            scene.left_rect, scene.right_rect, scene.num_disp, compute_right=True, **cv_p
        )

        # 1. CPU StereoSGBM
        r_cpu = run_cpu_sgbm(scene.left_rect, scene.right_rect, scene.num_disp, **cpu_p)
        m_cpu = evaluate_disparity_extended(
            "CPU_StereoSGBM", sid, r_cpu.disparity, scene.disp_gt, cost_L, scene.left_rect, scene.calib,
            en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
        )
        np.save(out_dir / f"{sid}_disp_cpu.npy", r_cpu.disparity)

        # 2. Native CUDA AD-Census 8-dir SGM
        r_cuda = run_cuda_sgm(scene.left_rect, scene.right_rect, scene.num_disp, **cv_p, **cuda_p, warmup=(idx == 0))
        m_cuda = evaluate_disparity_extended(
            "CUDA_AD_Census_SGM", sid, r_cuda.disparity, scene.disp_gt, cost_L, scene.left_rect, scene.calib,
            en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
        )
        np.save(out_dir / f"{sid}_disp_cuda.npy", r_cuda.disparity)

        print(f"  [CPU_StereoSGBM    ] MAE={m_cpu.disp_mae_px:.3f}px | Bad2={m_cpu.bad_2px_pct:.2f}% | Bad3={m_cpu.bad_3px_pct:.2f}% | Z_MAE={m_cpu.depth_mae_m:.4f}m | t={r_cpu.timings_ms['total_ms']:.0f}ms")
        print(f"  [CUDA_AD_Census_SGM] MAE={m_cuda.disp_mae_px:.3f}px | Bad2={m_cuda.bad_2px_pct:.2f}% | Bad3={m_cuda.bad_3px_pct:.2f}% | Z_MAE={m_cuda.depth_mae_m:.4f}m | t={r_cuda.timings_ms['total_ms']:.0f}ms (VRAM={r_cuda.extra['peak_alloc_vram_mb']:.0f}MB)")

        sc_rec = {
            "resolution": [int(scene.left_rect.shape[1]), int(scene.left_rect.shape[0])],
            "num_disp": int(scene.num_disp),
            "epipolar_dy_px": round(float(scene.epipolar_after_dy), 4),
            "cpu_sgbm": {"metrics": m_cpu.to_dict(), "timings_ms": r_cpu.timings_ms},
            "cuda_sgm": {"metrics": m_cuda.to_dict(), "timings_ms": r_cuda.timings_ms, "extra": r_cuda.extra},
        }

        # 3-5. v2 Hierarchical Classical SA, Ideal QAOA, Noisy QAOA
        for smode, shots_use in [
            ("classical_sa", 0),
            ("qaoa_ideal", int(v2_cfg["shots_sim_ideal"])),
            ("qaoa_noisy", int(v2_cfg["shots_sim_noisy"])),
        ]:
            res = run_v2_hierarchical_stereo(
                scene_id=sid,
                left_bgr=scene.left_rect,
                right_bgr=scene.right_rect,
                num_disp=scene.num_disp,
                scales=scales,
                solver_mode=smode,
                use_lrc_confidence=bool(v2_cfg["use_lrc_confidence"]),
                use_slanted_planes=bool(v2_cfg["use_slanted_planes"]),
                penalty_type=str(v2_cfg["penalty_type"]),
                cost_L_precomputed=cost_L,
                cost_R_precomputed=cost_R,
                cost_gpu_ms_precomputed=gpu_cost_ms,
                qaoa_reps=int(v2_cfg["qaoa_reps"]),
                shots=shots_use if shots_use > 0 else 512,
                guided_half_band=int(v2_cfg["guided_half_band"]),
                guided_prior_weight=float(v2_cfg["guided_prior_weight"]),
                seed=int(v2_cfg["seed"]),
                mps_bond_dim=int(v2_cfg.get("mps_bond_dim", 16)),
            )
            m_raw = evaluate_disparity_extended(
                f"v2_{smode}_raw", sid, res.raw_disparity, scene.disp_gt, cost_L, scene.left_rect, scene.calib,
                en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
            )
            m_ref = evaluate_disparity_extended(
                f"v2_Hybrid_{smode}", sid, res.refined_disparity, scene.disp_gt, cost_L, scene.left_rect, scene.calib,
                en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
            )
            np.save(out_dir / f"{sid}_disp_v2_{smode}_raw.npy", res.raw_disparity)
            np.save(out_dir / f"{sid}_disp_v2_{smode}_refined.npy", res.refined_disparity)

            print(
                f"  [v2_{smode:14s}] fine={res.fine_regions_optimized}/{res.fine_regions_total} | "
                f"E_fine: {res.fine_energy_init:.1f}->{res.fine_energy_final:.1f} | "
                f"RawMAE={m_raw.disp_mae_px:.2f} -> RefMAE={m_ref.disp_mae_px:.3f}px | "
                f"Bad2={m_ref.bad_2px_pct:.2f}% | BndMAE={m_ref.boundary_mae_px:.2f}px | "
                f"Z_MAE={m_ref.depth_mae_m:.4f}m | Opt={res.timings_ms['optimization_ms']:.0f}ms"
            )
            sc_rec[f"v2_{smode}"] = {
                "coarse_regions": [res.coarse_regions_optimized, res.coarse_regions_total],
                "fine_regions": [res.fine_regions_optimized, res.fine_regions_total],
                "total_circuits": res.total_circuits_executed,
                "fine_energy_init": res.fine_energy_init,
                "fine_energy_final": res.fine_energy_final,
                "fine_matching_final": res.fine_matching_final,
                "fine_smoothness_final": res.fine_smoothness_final,
                "timings_ms": res.timings_ms,
                "scale_logs": res.scale_logs,
                "metrics_raw": m_raw.to_dict(),
                "metrics_refined": m_ref.to_dict(),
            }

        summary["scenes"][sid] = sc_rec
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved Phase 4 v2 simulation summary to {sum_path}")


if __name__ == "__main__":
    main()
