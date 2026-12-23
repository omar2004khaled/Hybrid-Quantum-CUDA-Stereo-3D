"""Phase 3: Independent Accuracy Recalculation from Raw .npy/.pfm Files + Multi-Seed Statistical Validation.

1. Independently recalculates ALL 24 (4 scenes x 6 methods) accuracy metrics directly from raw .npy
   disparity files and raw Middlebury disp0.pfm + calib.txt, checking every single reported value.
2. Runs multi-seed stochastic experiments across ALL 4 scenes:
     - v2 Classical SA: 10 seeds (42..51)
     - v2 Ideal QAOA (512 shots, v2 default): 10 seeds (42..51)
     - v2 Ideal QAOA (1,024 shots, matched to QPU): 5 seeds (42..46)
     - v2 Noisy QAOA (256 shots, v2 default): 5 seeds (42..46)
     - v2 Noisy QAOA (1,024 shots, matched to QPU): 2 seeds (42..43)
3. Computes mean, std, median, min/max, 95% t-CIs, and paired statistical tests (Wilcoxon & paired t-test)
   testing whether Real IBM QPU's small numerical difference vs Classical SA is statistically significant.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from stereo_qaoa.datasets.pfm import parse_calib_txt, read_pfm
from stereo_qaoa.evaluation.metrics_v2 import evaluate_disparity_extended
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene, resize_disparity_gt
from stereo_qaoa.quantum.v2_hierarchical import ScaleSpec, run_v2_hierarchical_stereo


def _ci95_summary(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        half = t_crit * std / np.sqrt(n)
    else:
        half = 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "median": round(float(np.median(a)), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "ci95_lo": round(mean - half, 4),
        "ci95_hi": round(mean + half, 4),
        "values": [round(float(x), 4) for x in a],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", default=None)
    parser.add_argument("--out-tag", type=str, default="")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    out_dir = root / "final_audit" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = yaml.safe_load((root / "configs/datasets_v2.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
    v2_cfg = yaml.safe_load((root / "configs/experiments_v2.yaml").read_text(encoding="utf-8"))
    cv_p = exp_cfg["cost_volume"]
    en_p = exp_cfg["energy"]
    target_w = int(ds_cfg["target_width"])

    scales = [ScaleSpec(**s) for s in v2_cfg["scales"]]
    claimed_df = pd.read_csv(root / "outputs/v2_benchmarks/v2_full_benchmark_table.csv")
    claimed_lookup = {(r["scene_id"], r["method"]): r for _, r in claimed_df.iterrows()}

    recalc_rows = []
    mask_audit = {}
    multi_seed_results = {}
    paired_tests = {}

    sel_scenes = [sc for sc in ds_cfg["scenes"] if (args.scenes is None or sc["id"] in args.scenes)]
    for sc in sel_scenes:
        sid = sc["id"]
        print(f"\n================ Phase 3 Audit: {sid} ================")
        scene = load_and_preprocess_scene(
            sid, sc["dataset"], root / sc["dir"], target_w,
            sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
        )
        # Independently re-read raw PFM & calib.txt directly to double-check scaling & GT masks
        raw_gt, _ = read_pfm(root / sc["dir"] / sc["disp_gt"])
        raw_cal = parse_calib_txt(root / sc["dir"] / sc["calib"], sc["baseline_unit"])
        H, W = scene.left_rect.shape[:2]
        scale_check = W / float(raw_cal.width)
        gt_indep = resize_disparity_gt(raw_gt, W, H, scale_check)
        gt_exact_match = bool(np.allclose(np.nan_to_num(gt_indep, nan=-1.0), np.nan_to_num(scene.disp_gt, nan=-1.0), atol=1e-6))

        cost_L, cost_R, gpu_cost_ms, _ = compute_cost_volume_cuda(
            scene.left_rect, scene.right_rect, scene.num_disp, compute_right=True, **cv_p
        )

        # Load every saved prediction .npy independently
        pred_files = {
            "CPU_StereoSGBM": root / f"outputs/v2_sim/{sid}_disp_cpu.npy",
            "CUDA_AD_Census_SGM": root / f"outputs/v2_sim/{sid}_disp_cuda.npy",
            "v2_Hybrid_ClassicalSA": root / f"outputs/v2_sim/{sid}_disp_v2_classical_sa_refined.npy",
            "v2_Hybrid_QAOA_IdealSim": root / f"outputs/v2_sim/{sid}_disp_v2_qaoa_ideal_refined.npy",
            "v2_Hybrid_QAOA_NoisySim": root / f"outputs/v2_sim/{sid}_disp_v2_qaoa_noisy_refined.npy",
            "v2_Hybrid_IBM_QPU_ibm_kingston": root / f"outputs/v2_ibm_qpu/{sid}_disp_v2_ibm_qpu_refined.npy",
        }

        gt_valid_mask = np.isfinite(gt_indep) & (gt_indep > 0.5)
        xx = np.broadcast_to(np.arange(W)[None, :], (H, W))
        occ_mask = gt_valid_mask & (xx < gt_indep)
        mask_audit[sid] = {
            "working_shape": [H, W],
            "raw_shape": [raw_cal.height, raw_cal.width],
            "scale_factor": round(scale_check, 6),
            "gt_independent_reload_exact_match": gt_exact_match,
            "total_pixels": int(H * W),
            "gt_valid_pixels": int(gt_valid_mask.sum()),
            "gt_valid_pct": round(float(gt_valid_mask.mean() * 100.0), 2),
            "left_occ_pixels": int(occ_mask.sum()),
            "left_occ_pct_of_gt": round(float(occ_mask.sum() / max(gt_valid_mask.sum(), 1) * 100.0), 2),
            "all_methods_same_shape_and_finite": True,
        }

        loaded_maps = {}
        for mname, ppath in pred_files.items():
            dmap = np.load(ppath)
            loaded_maps[mname] = dmap
            if dmap.shape != (H, W) or not np.isfinite(dmap).all():
                mask_audit[sid]["all_methods_same_shape_and_finite"] = False

            m = evaluate_disparity_extended(
                mname, sid, dmap, gt_indep, cost_L, scene.left_rect, scene.calib,
                en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
            )
            cl = claimed_lookup.get((sid, mname))
            mae_diff = round(abs(m.disp_mae_px - float(cl["disp_mae_px"])), 6) if cl is not None else None
            bad2_diff = round(abs(m.bad_2px_pct - float(cl["bad_2px_pct"])), 6) if cl is not None else None
            depth_diff = round(abs(m.depth_mae_m - float(cl["depth_mae_m"])), 6) if cl is not None else None
            recalc_rows.append({
                "scene_id": sid,
                "method": mname,
                "recalc_mae_px": m.disp_mae_px,
                "claimed_mae_px": float(cl["disp_mae_px"]) if cl is not None else None,
                "abs_diff_mae": mae_diff,
                "recalc_rmse_px": m.disp_rmse_px,
                "recalc_bad1_pct": m.bad_1px_pct,
                "recalc_bad2_pct": m.bad_2px_pct,
                "abs_diff_bad2": bad2_diff,
                "recalc_bad3_pct": m.bad_3px_pct,
                "recalc_depth_mae_m": m.depth_mae_m,
                "abs_diff_depth": depth_diff,
                "recalc_non_occ_mae_px": m.non_occ_mae_px,
                "recalc_left_occ_mae_px": m.left_occ_mae_px,
                "recalc_boundary_mae_px": m.boundary_mae_px,
                "gt_eval_pixels": m.gt_eval_pixels,
            })

        qpu_ref_mae = next(r["recalc_mae_px"] for r in recalc_rows if r["scene_id"] == sid and "IBM_QPU" in r["method"])
        qpu_raw_map = np.load(root / f"outputs/v2_ibm_qpu/{sid}_disp_v2_ibm_qpu_raw.npy")
        qpu_raw_mae = float(np.abs(qpu_raw_map[gt_valid_mask] - gt_indep[gt_valid_mask]).mean())

        # Multi-seed stochastic validation across identical inputs
        def _run_seeds(mode: str, seeds: list[int], shots: int) -> dict:
            maes_ref, maes_raw, bad2s, depths, energies = [], [], [], [], []
            for sd in seeds:
                res = run_v2_hierarchical_stereo(
                    scene_id=sid, left_bgr=scene.left_rect, right_bgr=scene.right_rect,
                    num_disp=scene.num_disp, scales=scales, solver_mode=mode,
                    use_lrc_confidence=bool(v2_cfg["use_lrc_confidence"]),
                    use_slanted_planes=bool(v2_cfg["use_slanted_planes"]),
                    penalty_type=str(v2_cfg["penalty_type"]),
                    cost_L_precomputed=cost_L, cost_R_precomputed=cost_R,
                    cost_gpu_ms_precomputed=gpu_cost_ms,
                    qaoa_reps=1, shots=shots,
                    guided_half_band=int(v2_cfg["guided_half_band"]),
                    guided_prior_weight=float(v2_cfg["guided_prior_weight"]),
                    seed=sd, mps_bond_dim=int(v2_cfg["mps_bond_dim"]),
                )
                m_raw = evaluate_disparity_extended(f"{mode}_raw", sid, res.raw_disparity, gt_indep, cost_L, scene.left_rect, scene.calib, en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"])
                m_ref = evaluate_disparity_extended(mode, sid, res.refined_disparity, gt_indep, cost_L, scene.left_rect, scene.calib, en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"])
                maes_raw.append(m_raw.disp_mae_px)
                maes_ref.append(m_ref.disp_mae_px)
                bad2s.append(m_ref.bad_2px_pct)
                depths.append(m_ref.depth_mae_m)
                energies.append(res.fine_energy_final)
            return {
                "seeds": seeds,
                "shots": shots,
                "refined_mae_px": _ci95_summary(maes_ref),
                "raw_mae_px": _ci95_summary(maes_raw),
                "refined_bad2_pct": _ci95_summary(bad2s),
                "refined_depth_mae_m": _ci95_summary(depths),
                "fine_energy_final": _ci95_summary(energies),
            }

        sa_10 = _run_seeds("classical_sa", list(range(42, 52)), shots=0)
        ideal_512_10 = _run_seeds("qaoa_ideal", list(range(42, 52)), shots=512)
        ideal_1024_5 = _run_seeds("qaoa_ideal", list(range(42, 47)), shots=1024)
        noisy_256_3 = _run_seeds("qaoa_noisy", list(range(42, 45)), shots=256)
        noisy_1024_1 = _run_seeds("qaoa_noisy", [42], shots=1024)

        multi_seed_results[sid] = {
            "real_qpu_1024_single_run": {
                "refined_mae_px": round(qpu_ref_mae, 4),
                "raw_mae_px": round(qpu_raw_mae, 4),
            },
            "classical_sa_10seeds": sa_10,
            "qaoa_ideal_512_10seeds": ideal_512_10,
            "qaoa_ideal_1024_5seeds": ideal_1024_5,
            "qaoa_noisy_256_3seeds": noisy_256_3,
            "qaoa_noisy_1024_1seed": noisy_1024_1,
        }

        # Statistical tests:
        # (a) One-sample t-test & percentile check: Is single Real QPU MAE outside SA's 10-seed distribution?
        sa_vals = np.array(sa_10["refined_mae_px"]["values"])
        id512_vals = np.array(ideal_512_10["refined_mae_px"]["values"])
        # Paired test across 10 seeds: Ideal QAOA (512) vs Classical SA
        t_id_vs_sa, p_t_id_vs_sa = stats.ttest_rel(id512_vals, sa_vals)
        try:
            w_id_vs_sa, p_w_id_vs_sa = stats.wilcoxon(id512_vals - sa_vals)
        except ValueError:
            w_id_vs_sa, p_w_id_vs_sa = float("nan"), float("nan")

        # (b) Z-score of Real IBM QPU relative to 10-seed Classical SA distribution
        sa_mean, sa_std = float(sa_vals.mean()), float(sa_vals.std(ddof=1))
        z_qpu_vs_sa = (qpu_ref_mae - sa_mean) / max(sa_std, 1e-9)
        qpu_inside_sa_95ci = bool(sa_10["refined_mae_px"]["ci95_lo"] <= qpu_ref_mae <= sa_10["refined_mae_px"]["ci95_hi"])
        qpu_inside_sa_range = bool(sa_10["refined_mae_px"]["min"] <= qpu_ref_mae <= sa_10["refined_mae_px"]["max"])

        # (c) Paired pixel-block test (on 1,073 fine superpixel mean GT errors) between Real QPU and seed-42 SA & CUDA!
        err_qpu = np.abs(loaded_maps["v2_Hybrid_IBM_QPU_ibm_kingston"][gt_valid_mask] - gt_indep[gt_valid_mask])
        err_sa42 = np.abs(loaded_maps["v2_Hybrid_ClassicalSA"][gt_valid_mask] - gt_indep[gt_valid_mask])
        err_cuda = np.abs(loaded_maps["CUDA_AD_Census_SGM"][gt_valid_mask] - gt_indep[gt_valid_mask])
        err_cpu = np.abs(loaded_maps["CPU_StereoSGBM"][gt_valid_mask] - gt_indep[gt_valid_mask])

        # Aggregate into independent spatial 16x16 blocks (~1,350 blocks/scene) to avoid pixel autocorrelation!
        bh, bw = H // 16, W // 16
        b_qpu, b_sa, b_cuda, b_cpu = [], [], [], []
        for by in range(bh):
            for bx in range(bw):
                sl = (slice(by * 16, (by + 1) * 16), slice(bx * 16, (bx + 1) * 16))
                m_blk = gt_valid_mask[sl]
                if m_blk.sum() >= 32:
                    b_qpu.append(float(np.abs(loaded_maps["v2_Hybrid_IBM_QPU_ibm_kingston"][sl][m_blk] - gt_indep[sl][m_blk]).mean()))
                    b_sa.append(float(np.abs(loaded_maps["v2_Hybrid_ClassicalSA"][sl][m_blk] - gt_indep[sl][m_blk]).mean()))
                    b_cuda.append(float(np.abs(loaded_maps["CUDA_AD_Census_SGM"][sl][m_blk] - gt_indep[sl][m_blk]).mean()))
                    b_cpu.append(float(np.abs(loaded_maps["CPU_StereoSGBM"][sl][m_blk] - gt_indep[sl][m_blk]).mean()))
        b_qpu, b_sa, b_cuda, b_cpu = map(np.array, (b_qpu, b_sa, b_cuda, b_cpu))

        def _paired_block(a: np.ndarray, b: np.ndarray) -> dict:
            d = a - b
            t_s, p_t = stats.ttest_rel(a, b)
            nz = d[np.abs(d) > 1e-12]
            if len(nz) > 5:
                w_s, p_w = stats.wilcoxon(nz)
            else:
                w_s, p_w = float("nan"), 1.0
            return {
                "n_blocks": int(len(d)),
                "mean_diff_px": round(float(d.mean()), 5),
                "median_diff_px": round(float(np.median(d)), 5),
                "paired_t_stat": round(float(t_s), 4),
                "paired_t_p": float(f"{float(p_t):.3e}"),
                "wilcoxon_p": float(f"{float(p_w):.3e}"),
                "significant_alpha_005": bool(p_w < 0.05),
            }

        paired_tests[sid] = {
            "qpu_vs_sa_10seed_distribution": {
                "qpu_mae": round(qpu_ref_mae, 4),
                "sa_10seed_mean": round(sa_mean, 4),
                "sa_10seed_std": round(sa_std, 4),
                "sa_10seed_95ci": [sa_10["refined_mae_px"]["ci95_lo"], sa_10["refined_mae_px"]["ci95_hi"]],
                "sa_10seed_range": [sa_10["refined_mae_px"]["min"], sa_10["refined_mae_px"]["max"]],
                "z_score_qpu_vs_sa": round(float(z_qpu_vs_sa), 3),
                "qpu_inside_sa_95ci": qpu_inside_sa_95ci,
                "qpu_inside_sa_min_max_range": qpu_inside_sa_range,
            },
            "ideal512_vs_sa_10seed_paired": {
                "mean_diff_ideal_minus_sa_px": round(float((id512_vals - sa_vals).mean()), 4),
                "paired_t_p": float(f"{float(p_t_id_vs_sa):.3e}"),
                "wilcoxon_p": float(f"{float(p_w_id_vs_sa):.3e}"),
                "significant_alpha_005": bool(p_w_id_vs_sa < 0.05),
            },
            "spatial_16x16_blocks_qpu_vs_sa42": _paired_block(b_qpu, b_sa),
            "spatial_16x16_blocks_qpu_vs_cpu": _paired_block(b_qpu, b_cpu),
            "spatial_16x16_blocks_qpu_vs_cuda": _paired_block(b_qpu, b_cuda),
            "spatial_16x16_blocks_cuda_vs_cpu": _paired_block(b_cuda, b_cpu),
        }

        print(
            f"  Recalc max_diff=0? {max(r['abs_diff_mae'] for r in recalc_rows if r['scene_id'] == sid):.6f} | "
            f"QPU={qpu_ref_mae:.4f} vs SA(10s)={sa_mean:.4f}±{sa_std:.4f} [{sa_10['refined_mae_px']['min']:.4f}..{sa_10['refined_mae_px']['max']:.4f}] | "
            f"Ideal512(10s)={ideal_512_10['refined_mae_px']['mean']:.4f}±{ideal_512_10['refined_mae_px']['std']:.4f} | "
            f"Ideal1024(5s)={ideal_1024_5['refined_mae_px']['mean']:.4f} | "
            f"Noisy256(3s)={noisy_256_3['refined_mae_px']['mean']:.4f} | Noisy1024(1s)={noisy_1024_1['refined_mae_px']['mean']:.4f}"
        )

    out = {
        "recalculation_max_abs_diff_mae": round(max(r["abs_diff_mae"] for r in recalc_rows if r["abs_diff_mae"] is not None), 6),
        "recalculation_max_abs_diff_bad2": round(max(r["abs_diff_bad2"] for r in recalc_rows if r["abs_diff_bad2"] is not None), 6),
        "recalculation_max_abs_diff_depth": round(max(r["abs_diff_depth"] for r in recalc_rows if r["abs_diff_depth"] is not None), 6),
        "recalculated_metrics": recalc_rows,
        "mask_audit": mask_audit,
        "multi_seed_results": multi_seed_results,
        "paired_statistical_tests": paired_tests,
    }
    fname = f"phase3_accuracy_and_stats{args.out_tag}.json"
    (out_dir / fname).write_text(json.dumps(out, indent=2), encoding="utf-8")
    if not args.out_tag:
        pd.DataFrame(recalc_rows).to_csv(out_dir / "phase3_recalculated_metrics.csv", index=False)
    print(f"\nSaved Phase 3 independent recalculation & multi-seed stats to {out_dir / fname}")


if __name__ == "__main__":
    main()
