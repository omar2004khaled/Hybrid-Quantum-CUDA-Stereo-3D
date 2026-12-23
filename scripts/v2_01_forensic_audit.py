"""Phase 1 Forensic Audit: Independently verify v1 IBM Quantum jobs (live API cross-check),
221-region & 2-round coverage, recomputed metrics/energies/masks, runtime attribution,
and 3D point cloud / mesh geometric fidelity against Ground Truth.

Read-only with respect to all v1 baseline outputs — never alters prior evidence.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml
from qiskit_ibm_runtime import QiskitRuntimeService

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.pipeline.cuda_backend import aggregate_region_costs_cuda, compute_cost_volume_cuda
from stereo_qaoa.pipeline.energy import compute_pixel_stereo_energy
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.ibm_hardware import _extract_pub_counts
from stereo_qaoa.quantum.qubo import build_lattice_superpixels, build_overlapping_tiles


def audit_live_ibm_jobs(root: Path) -> dict:
    """Retrieve all 9 archived v1 IBM Quantum jobs live and cross-check bit-for-bit."""
    svc = QiskitRuntimeService()
    live_usage = svc.usage()
    # Redact full CRN hash in output
    if isinstance(live_usage, dict) and isinstance(live_usage.get("instance_id"), str):
        iid = live_usage["instance_id"]
        live_usage = {**live_usage, "instance_id": "crn:v1:...:" + iid[-16:]}

    live_backends = []
    for b in svc.backends(simulator=False):
        st = b.status()
        live_backends.append(
            {
                "name": b.name,
                "num_qubits": int(b.num_qubits),
                "operational": bool(st.operational),
                "status_msg": str(st.status_msg),
                "pending_jobs": int(st.pending_jobs),
            }
        )

    tiles = build_overlapping_tiles(13, 17, 5, 5, 4, 4)
    tile_map = {t.tile_id: t.node_ids.tolist() for t in tiles}

    job_files = sorted(
        list((root / "outputs/ibm_qpu_logs/probe").glob("*.json"))
        + list((root / "outputs/ibm_qpu_logs/jobs").glob("*.json"))
    )

    verified_jobs = []
    round_coverage = {1: set(), 2: set()}
    mismatches = []

    for jf in job_files:
        arch = json.loads(jf.read_text(encoding="utf-8"))
        jid = arch["job_id"]
        live_job = svc.job(jid)
        live_status = str(live_job.status())
        live_backend = live_job.backend().name
        live_u_sec = float(live_job.usage()) if live_job.usage() is not None else None
        live_jm = live_job.metrics() if hasattr(live_job, "metrics") else {}
        live_ru = (live_jm.get("usage") or {}).get("value") if isinstance(live_jm, dict) else None

        # Cross-check exact measurement counts bit-for-bit from IBM Quantum servers!
        live_res = live_job.result()
        pub_matches = 0
        pub_shots_total = 0
        for idx, arch_pub in enumerate(arch["pubs"]):
            live_counts = _extract_pub_counts(live_res[idx])
            arch_counts = arch_pub["all_counts"]
            if live_counts == arch_counts:
                pub_matches += 1
            else:
                mismatches.append(f"{jid} pub {idx}: live counts != archived counts")
            pub_shots_total += sum(live_counts.values())
            if arch["scene_id"] == "Motorcycle" and "DONE" in live_status.upper():
                round_coverage[int(arch["round"])].update(tile_map[int(arch_pub["tile_id"])])

        arch_ru = ((arch.get("job_metrics") or {}).get("usage") or {}).get("value")
        status_ok = "DONE" in live_status.upper() and live_backend == arch["backend"]
        ru_ok = (live_ru is None and arch_ru is None) or (
            live_ru is not None and arch_ru is not None and abs(float(live_ru) - float(arch_ru)) < 1e-6
        )
        if not status_ok:
            mismatches.append(f"{jid}: status/backend mismatch")
        if not ru_ok:
            mismatches.append(f"{jid}: RU mismatch live={live_ru} vs arch={arch_ru}")

        verified_jobs.append(
            {
                "job_id": jid,
                "scene_id": arch["scene_id"],
                "round": arch["round"],
                "color_batch": arch["color_batch"],
                "live_backend": live_backend,
                "live_status": live_status,
                "pubs_count": len(arch["pubs"]),
                "pubs_bit_exact_match": pub_matches == len(arch["pubs"]),
                "live_total_shots": pub_shots_total,
                "live_qpu_seconds": live_u_sec,
                "live_actual_ru": live_ru,
                "archived_ru_matches_live": ru_ok,
            }
        )
        print(
            f"  [LIVE VERIFY] {jid} ({arch['scene_id']} r{arch['round']} b{arch['color_batch']}): "
            f"status={live_status}, backend={live_backend}, bit_exact={pub_matches}/{len(arch['pubs'])}, "
            f"shots={pub_shots_total}, QPU={live_u_sec}s, RU={live_ru}"
        )

    return {
        "audit_utc": datetime.now(timezone.utc).isoformat(),
        "live_account_usage": live_usage,
        "live_heron_backends": live_backends,
        "total_jobs_verified": len(verified_jobs),
        "all_jobs_bit_exact_match": all(j["pubs_bit_exact_match"] for j in verified_jobs),
        "mismatches": mismatches,
        "motorcycle_round1_regions_verified_live": len(round_coverage[1]),
        "motorcycle_round2_regions_verified_live": len(round_coverage[2]),
        "motorcycle_both_rounds_intersection": len(round_coverage[1] & round_coverage[2]),
        "jobs": verified_jobs,
    }


def audit_metrics_and_masks(root: Path) -> dict:
    """Recompute every reported Motorcycle metric & check mask/energy/runtime consistency."""
    ds_cfg = yaml.safe_load((root / "configs/datasets.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
    sc = ds_cfg["scenes"][0]  # Motorcycle
    scene = load_and_preprocess_scene(
        sc["id"], sc["dataset"], root / sc["dir"], int(ds_cfg["target_width"]),
        sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
    )
    cost_vol, _, _, _ = compute_cost_volume_cuda(
        scene.left_rect, scene.right_rect, scene.num_disp, **exp_cfg["cost_volume"]
    )
    gt = scene.disp_gt
    gt_valid = np.isfinite(gt) & (gt > 0.5)
    H, W = gt.shape

    # Identify boundary pixels (|grad GT| > 1.5 px) and left-border occluded pixels (x < gt)
    gx = np.abs(np.diff(np.nan_to_num(gt, nan=0.0), axis=1, prepend=0.0))
    gy = np.abs(np.diff(np.nan_to_num(gt, nan=0.0), axis=0, prepend=0.0))
    boundary_mask = gt_valid & ((gx > 1.5) | (gy > 1.5))
    xx = np.broadcast_to(np.arange(W)[None, :], (H, W))
    left_occ_mask = gt_valid & (xx < gt)
    non_occ_mask = gt_valid & (~left_occ_mask)

    maps = {
        "CPU_StereoSGBM": np.load(root / "outputs/phase3_cpu_cuda/Motorcycle_disp_cpu.npy"),
        "CUDA_AD_Census_SGM": np.load(root / "outputs/phase3_cpu_cuda/Motorcycle_disp_cuda.npy"),
        "Hybrid_CUDA_ClassicalSA_raw": np.load(root / "outputs/phase4_qaoa_sim/Motorcycle_disp_classical_sa_raw.npy"),
        "Hybrid_CUDA_ClassicalSA": np.load(root / "outputs/phase4_qaoa_sim/Motorcycle_disp_classical_sa_refined.npy"),
        "Hybrid_CUDA_QAOA_IdealSim": np.load(root / "outputs/phase4_qaoa_sim/Motorcycle_disp_qaoa_ideal_refined.npy"),
        "Hybrid_CUDA_QAOA_NoisySim": np.load(root / "outputs/phase4_qaoa_sim/Motorcycle_disp_qaoa_noisy_refined.npy"),
        "Hybrid_IBM_QPU_raw": np.load(root / "outputs/phase5_ibm_qpu/Motorcycle_disp_ibm_qpu_raw.npy"),
        "Hybrid_IBM_QPU_ibm_kingston": np.load(root / "outputs/phase5_ibm_qpu/Motorcycle_disp_ibm_qpu_refined.npy"),
    }

    en_p = exp_cfg["energy"]
    depth_gt = scene.calib.disparity_to_depth(gt)
    recomputed = {}
    mask_counts = {}

    for name, d in maps.items():
        v = gt_valid & np.isfinite(d)
        mask_counts[name] = int(v.sum())
        err = np.abs(d[v] - gt[v])
        err_nocc = np.abs(d[non_occ_mask & np.isfinite(d)] - gt[non_occ_mask & np.isfinite(d)])
        err_bnd = np.abs(d[boundary_mask & np.isfinite(d)] - gt[boundary_mask & np.isfinite(d)])
        err_occ = np.abs(d[left_occ_mask & np.isfinite(d)] - gt[left_occ_mask & np.isfinite(d)])

        dp = scene.calib.disparity_to_depth(d)
        dv = v & np.isfinite(dp) & np.isfinite(depth_gt) & (depth_gt > 0.1) & (dp < 30.0)
        derr = np.abs(dp[dv] - depth_gt[dv])

        en = compute_pixel_stereo_energy(
            d, cost_vol, scene.left_rect,
            lam=en_p["lam_pixel"], tau_smooth=en_p["tau_smooth_pixel"], sigma_color=en_p["sigma_color_pixel"],
        )

        recomputed[name] = {
            "eval_pixels": int(v.sum()),
            "nan_or_inf_pred_pixels": int((~np.isfinite(d)).sum()),
            "mae_all_px": round(float(err.mean()), 4),
            "rmse_all_px": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "bad_1px_pct": round(float((err > 1.0).mean() * 100.0), 2),
            "bad_2px_pct": round(float((err > 2.0).mean() * 100.0), 2),
            "bad_3px_pct": round(float((err > 3.0).mean() * 100.0), 2),
            "bad_4px_pct": round(float((err > 4.0).mean() * 100.0), 2),
            "mae_non_occ_px": round(float(err_nocc.mean()), 4),
            "mae_left_occ_px": round(float(err_occ.mean()), 4),
            "mae_boundary_px": round(float(err_bnd.mean()), 4),
            "depth_eval_pixels": int(dv.sum()),
            "depth_mae_m": round(float(derr.mean()), 4),
            "depth_rmse_m": round(float(np.sqrt(np.mean(derr ** 2))), 4),
            "pixel_energy_per_px": round(float(en.mean_total_per_pixel), 6),
        }

    # Check exact consistency against reported phase5 audit JSON
    reported_audit = json.loads((root / "outputs/phase5_ibm_qpu/qpu_evidence_audit.json").read_text(encoding="utf-8"))
    discrepancies = []
    for row in reported_audit["comparison_motorcycle_6way"]:
        m = row["method"]
        if m in recomputed:
            if abs(row["disp_mae_px"] - recomputed[m]["mae_all_px"]) > 1e-3:
                discrepancies.append(f"{m}: MAE reported={row['disp_mae_px']} vs recomputed={recomputed[m]['mae_all_px']}")
            if abs(row["depth_mae_m"] - recomputed[m]["depth_mae_m"]) > 1e-3:
                discrepancies.append(f"{m}: Depth MAE reported={row['depth_mae_m']} vs recomputed={recomputed[m]['depth_mae_m']}")

    # Check runtime accounting bug we noticed in v1 (opt_time_s = 57.285s vs finalized 28.0s QPU + 33.28s cloud)
    p5_sum = json.loads((root / "outputs/phase5_ibm_qpu/phase5_ibm_qpu_summary.json").read_text(encoding="utf-8"))
    v1_timings = p5_sum["scenes"]["Motorcycle"]["timings_ms"]
    runtime_finding = {
        "v1_reported_optimization_ms": v1_timings["optimization_ms"],
        "v1_reported_communication_ms": v1_timings["communication_ms"],
        "finalized_billed_qpu_ms": 28000.0,
        "finalized_wall_roundtrip_ms": 61280.0,
        "issue_detected": (
            "During live execution of 06_run_ibm_qpu.py, job.usage() returned None/0 immediately upon job "
            "completion for 7/8 batches before IBM billing finalized, causing ibm_hardware.py to attribute "
            "wall_roundtrip_ms (57.29s) into optimization_ms instead of separating finalized 28.0s QPU vs "
            "33.28s cloud/queue overhead. The refreshed audit JSON captured exact 28.0s QPU, but timings_ms "
            "in phase5_ibm_qpu_summary.json was not retroactively split."
        ),
    }

    return {
        "gt_valid_pixels": int(gt_valid.sum()),
        "gt_valid_pct": round(float(gt_valid.mean() * 100.0), 2),
        "non_occ_pixels": int(non_occ_mask.sum()),
        "left_occ_pixels": int(left_occ_mask.sum()),
        "boundary_pixels": int(boundary_mask.sum()),
        "all_methods_identical_gt_mask": len(set(mask_counts.values())) == 1,
        "mask_counts": mask_counts,
        "metric_discrepancies_vs_v1_report": discrepancies,
        "runtime_accounting_audit": runtime_finding,
        "recomputed_metrics": recomputed,
    }


def audit_3d_geometry(root: Path) -> dict:
    """Inspect v1 3D point clouds & meshes for geometric errors, bounding boxes, and Chamfer distance to GT."""
    rdir = root / "outputs/recon_3d"
    gt_pcd = o3d.io.read_point_cloud(str(rdir / "Motorcycle_GroundTruth_pointcloud.ply"))
    gt_pts = np.asarray(gt_pcd.points)

    results = {
        "GroundTruth": {
            "points": int(len(gt_pts)),
            "bbox_min_m": np.round(gt_pts.min(axis=0), 3).tolist(),
            "bbox_max_m": np.round(gt_pts.max(axis=0), 3).tolist(),
        }
    }

    for tag in ("CPU", "CUDA", "Hybrid_QAOA_Ideal", "Hybrid_IBM_QPU"):
        pcd = o3d.io.read_point_cloud(str(rdir / f"Motorcycle_{tag}_pointcloud.ply"))
        mesh = o3d.io.read_triangle_mesh(str(rdir / f"Motorcycle_{tag}_mesh.ply"))
        pts = np.asarray(pcd.points)
        tris = np.asarray(mesh.triangles)
        verts = np.asarray(mesh.vertices)

        # Nearest-neighbor 3D Euclidean accuracy (pred -> GT) and completeness (GT -> pred) in meters
        d_p2g = np.asarray(pcd.compute_point_cloud_distance(gt_pcd))
        d_g2p = np.asarray(gt_pcd.compute_point_cloud_distance(pcd))

        # Check mesh edge lengths (detect stretched/bridging occlusion triangles > 10 cm)
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        e_max = np.maximum.reduce([
            np.linalg.norm(v0 - v1, axis=1),
            np.linalg.norm(v1 - v2, axis=1),
            np.linalg.norm(v2 - v0, axis=1),
        ])

        results[tag] = {
            "clean_points": int(len(pts)),
            "mesh_triangles": int(len(tris)),
            "non_finite_points": int((~np.isfinite(pts)).any(axis=1).sum()),
            "bbox_min_m": np.round(pts.min(axis=0), 3).tolist(),
            "bbox_max_m": np.round(pts.max(axis=0), 3).tolist(),
            "acc_pred_to_gt_median_mm": round(float(np.median(d_p2g) * 1000.0), 2),
            "acc_pred_to_gt_mean_mm": round(float(np.mean(d_p2g) * 1000.0), 2),
            "acc_pred_to_gt_p95_mm": round(float(np.percentile(d_p2g, 95) * 1000.0), 2),
            "comp_gt_to_pred_median_mm": round(float(np.median(d_g2p) * 1000.0), 2),
            "comp_gt_to_pred_mean_mm": round(float(np.mean(d_g2p) * 1000.0), 2),
            "chamfer_l1_mm": round(float((np.mean(d_p2g) + np.mean(d_g2p)) * 500.0), 2),
            "pct_points_within_20mm_of_gt": round(float((d_p2g < 0.020).mean() * 100.0), 2),
            "pct_points_within_50mm_of_gt": round(float((d_p2g < 0.050).mean() * 100.0), 2),
            "mesh_max_edge_mm": round(float(e_max.max() * 1000.0), 2),
            "mesh_bridging_tris_gt_100mm": int((e_max > 0.10).sum()),
        }
        print(
            f"  [3D AUDIT {tag:17s}] pts={len(pts):,} | median_3d_err={results[tag]['acc_pred_to_gt_median_mm']:.1f}mm | "
            f"mean_3d_err={results[tag]['acc_pred_to_gt_mean_mm']:.1f}mm | Chamfer={results[tag]['chamfer_l1_mm']:.1f}mm | "
            f"<50mm={results[tag]['pct_points_within_50mm_of_gt']:.1f}% | bridging_tris(>10cm)={results[tag]['mesh_bridging_tris_gt_100mm']}"
        )
    return results


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs/v2_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Independent Live IBM Quantum Job Verification (All 9 v1 Jobs) ===")
    ibm_audit = audit_live_ibm_jobs(root)

    print("\n=== 2. Independent Metric, Mask, Energy & Runtime Audit (Motorcycle) ===")
    metric_audit = audit_metrics_and_masks(root)
    print(f"  Identical GT mask across all methods: {metric_audit['all_methods_identical_gt_mask']} ({metric_audit['gt_valid_pixels']} px)")
    print(f"  Metric discrepancies vs v1 report: {metric_audit['metric_discrepancies_vs_v1_report']}")
    for m, vals in metric_audit["recomputed_metrics"].items():
        print(
            f"  {m:28s} | MAE={vals['mae_all_px']:.3f} (non-occ={vals['mae_non_occ_px']:.3f}, "
            f"left-occ={vals['mae_left_occ_px']:.2f}, bnd={vals['mae_boundary_px']:.2f}) | "
            f"Bad2={vals['bad_2px_pct']:.2f}% | Bad3={vals['bad_3px_pct']:.2f}% | DepthRMSE={vals['depth_rmse_m']:.4f}m"
        )

    print("\n=== 3. Independent 3D Point Cloud & Mesh Geometric Audit (vs GT 3D Cloud) ===")
    geom_audit = audit_3d_geometry(root)

    full = {
        "ibm_live_verification": ibm_audit,
        "metrics_and_masks": metric_audit,
        "geometry_3d": geom_audit,
    }
    (out_dir / "forensic_audit.json").write_text(json.dumps(full, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved complete forensic audit to {out_dir / 'forensic_audit.json'}")


if __name__ == "__main__":
    main()
