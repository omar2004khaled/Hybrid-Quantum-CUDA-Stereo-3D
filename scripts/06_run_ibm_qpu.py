"""Phase 5B: Execute FULL-IMAGE (100% of regions) Hybrid CUDA + IBM Quantum QPU QAOA Stereo Optimization.

Runs every overlapping 5x5 (25-qubit) tile covering 100% of all 221 superpixels in 4 conflict-free
batched SamplerV2 jobs per round on an actual IBM Heron quantum processor, logging full provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.evaluation.metrics import evaluate_disparity_map
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.hybrid_stereo import run_hybrid_stereo_pipeline
from stereo_qaoa.quantum.ibm_hardware import (
    connect_ibm_service,
    make_ibm_qpu_batch_solver,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-image Hybrid CUDA + IBM QPU QAOA stereo optimization.")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["Motorcycle", "Vintage", "Adirondack"],
        help="Scene IDs from configs/datasets.yaml to execute on real IBM QPU.",
    )
    parser.add_argument("--backend", type=str, default=None, help="IBM QPU backend name (default: least busy).")
    parser.add_argument("--shots", type=int, default=1024, help="Shots per QAOA circuit on QPU.")
    parser.add_argument("--rounds", type=int, default=2, help="Number of full-image Fusion-Move rounds.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((root / "configs" / "datasets.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    out_dir = root / "outputs" / "phase5_ibm_qpu"
    log_dir = root / "outputs" / "ibm_qpu_logs" / "jobs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    service = connect_ibm_service()
    usage_before = None
    try:
        usage_before = service.usage()
    except Exception:
        pass

    backend = service.backend(args.backend) if args.backend else service.least_busy(
        operational=True, simulator=False, min_num_qubits=25
    )
    print(f"=== Executing Full-Image Stereo QAOA on Real IBM QPU: {backend.name} ({backend.num_qubits} qubits) ===")

    hq = exp_cfg["hybrid_quantum"]
    en_p = exp_cfg["energy"]
    cv_p = exp_cfg["cost_volume"]
    target_w = int(ds_cfg["target_width"])
    scene_map = {s["id"]: s for s in ds_cfg["scenes"]}

    summary_path = out_dir / "phase5_ibm_qpu_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {"backend": backend.name, "usage_before": usage_before, "scenes": {}}

    for sid in args.scenes:
        if sid not in scene_map:
            raise ValueError(f"Unknown scene ID {sid!r}. Available: {list(scene_map.keys())}")
        sc_entry = scene_map[sid]
        print(f"\n=== Real IBM QPU Full-Image Scene: {sid} ({args.rounds} rounds x 12 overlapping 25q tiles) ===")
        scene = load_and_preprocess_scene(
            scene_id=sid,
            dataset=sc_entry["dataset"],
            scene_dir=root / sc_entry["dir"],
            target_width=target_w,
            left_name=sc_entry["left"],
            right_name=sc_entry["right"],
            disp_name=sc_entry["disp_gt"],
            calib_name=sc_entry["calib"],
            baseline_unit=sc_entry["baseline_unit"],
        )
        cost_vol, _, gpu_cost_ms, _ = compute_cost_volume_cuda(
            scene.left_rect, scene.right_rect, scene.num_disp, **cv_p
        )

        qpu_solver = make_ibm_qpu_batch_solver(
            backend=backend,
            scene_id=sid,
            reps=int(hq["qaoa_reps"]),
            shots=args.shots,
            optimization_level=3,
            log_dir=log_dir,
            seed=int(hq["seed"]),
        )

        res = run_hybrid_stereo_pipeline(
            scene_id=sid,
            left_bgr=scene.left_rect,
            right_bgr=scene.right_rect,
            num_disp=scene.num_disp,
            solver_mode="qaoa_ibm_qpu",
            custom_batch_solver=qpu_solver,
            method_label=f"Hybrid_CUDA_IBM_QPU_{backend.name}",
            cost_volume_precomputed=cost_vol,
            cost_gpu_ms_precomputed=gpu_cost_ms,
            grid_rows=int(hq["grid_rows"]),
            grid_cols=int(hq["grid_cols"]),
            tile_rows=int(hq["tile_rows"]),
            tile_cols=int(hq["tile_cols"]),
            tile_stride_r=int(hq["tile_stride_r"]),
            tile_stride_c=int(hq["tile_stride_c"]),
            lam_reg=float(en_p["lam_region"]),
            tau_smooth_reg=float(en_p["tau_smooth_region"]),
            sigma_color_reg=float(en_p["sigma_color_region"]),
            fusion_rounds=args.rounds,
            candidate_min_sep=int(hq["candidate_min_sep"]),
            qaoa_reps=int(hq["qaoa_reps"]),
            shots=args.shots,
            guided_half_band=int(hq["guided_half_band"]),
            guided_prior_weight=float(hq["guided_prior_weight"]),
            seed=int(hq["seed"]),
        )

        m_raw = evaluate_disparity_map(
            f"{res.method}_raw", sid, res.raw_region_disparity, scene.disp_gt,
            cost_vol, scene.left_rect, scene.calib,
            lam_pixel=en_p["lam_pixel"], tau_smooth=en_p["tau_smooth_pixel"], sigma_color=en_p["sigma_color_pixel"],
        )
        m_ref = evaluate_disparity_map(
            res.method, sid, res.refined_disparity, scene.disp_gt,
            cost_vol, scene.left_rect, scene.calib,
            lam_pixel=en_p["lam_pixel"], tau_smooth=en_p["tau_smooth_pixel"], sigma_color=en_p["sigma_color_pixel"],
        )

        tot_qpu_s = sum(
            float(j["qpu_usage_seconds"]) for j in res.hardware_jobs if j.get("qpu_usage_seconds") is not None
        )
        print(
            f"  [IBM QPU {backend.name}] coverage={res.regions_optimized_by_solver}/{res.total_regions} (100%) | "
            f"E_reg: {res.region_energy_init:.2f} -> {res.region_energy_final:.2f} | "
            f"Raw MAE={m_raw.disp_mae_px:.2f}px | Refined MAE={m_ref.disp_mae_px:.2f}px, "
            f"Bad2={m_ref.bad_2px_pct:.1f}%, DepthMAE={m_ref.depth_mae_m:.4f}m | "
            f"QPU usage={tot_qpu_s:.2f}s across {len(res.hardware_jobs)} batched jobs"
        )

        np.save(out_dir / f"{sid}_disp_ibm_qpu_raw.npy", res.raw_region_disparity)
        np.save(out_dir / f"{sid}_disp_ibm_qpu_refined.npy", res.refined_disparity)

        summary["scenes"][sid] = {
            "backend": backend.name,
            "method": res.method,
            "region_energy_init": res.region_energy_init,
            "region_energy_final": res.region_energy_final,
            "region_matching_final": res.region_matching_final,
            "region_smoothness_final": res.region_smoothness_final,
            "regions_optimized": res.regions_optimized_by_solver,
            "total_regions": res.total_regions,
            "full_image_coverage_pct": res.extra["full_image_coverage_pct"],
            "total_qpu_usage_seconds": round(tot_qpu_s, 3),
            "timings_ms": res.timings_ms,
            "metrics_raw": m_raw.to_dict(),
            "metrics_refined": m_ref.to_dict(),
            "hardware_jobs": res.hardware_jobs,
            "rounds_summary": [
                {
                    "round": rl["round"],
                    "energy_start": rl["energy_start"],
                    "energy_end": rl["energy_end"],
                    "energy_reduction": rl["energy_reduction"],
                    "total_flips": rl["total_flips"],
                    "tiles_improved": rl["tiles_improved"],
                }
                for rl in res.round_logs
            ],
        }
        # Persist immediately after every scene so no QPU results can ever be lost
        summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    try:
        summary["usage_after"] = service.usage()
    except Exception:
        pass
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved Phase 5 real IBM QPU summary to {summary_path}")


if __name__ == "__main__":
    main()
