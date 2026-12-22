"""Phase 5 Evidence & Audit Aggregator:
Parses all archived IBM Quantum hardware job logs, verifies 221/221 region participation,
extracts official IBM Resource Units (RUs) and QPU seconds, and builds the complete 6-way
Motorcycle comparison table + real-vs-simulator energy analysis.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.quantum.qubo import build_overlapping_tiles


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p3 = json.loads((root / "outputs/phase3_cpu_cuda/phase3_summary.json").read_text(encoding="utf-8"))
    p4 = json.loads((root / "outputs/phase4_qaoa_sim/phase4_summary.json").read_text(encoding="utf-8"))
    p5 = json.loads((root / "outputs/phase5_ibm_qpu/phase5_ibm_qpu_summary.json").read_text(encoding="utf-8"))
    probe_rep = json.loads((root / "outputs/ibm_qpu_logs/ibm_feasibility_and_probe.json").read_text(encoding="utf-8"))
    jobs_dir = root / "outputs/ibm_qpu_logs/jobs"

    tiles = build_overlapping_tiles(13, 17, 5, 5, 4, 4)
    tile_nodes_map = {t.tile_id: t.node_ids.tolist() for t in tiles}

    # Parse every archived real IBM QPU job JSON for Motorcycle
    job_rows = []
    pub_rows = []
    covered_by_round: dict[int, set[int]] = {}
    failed_jobs = []

    for jf in sorted(jobs_dir.glob("Motorcycle_*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        status = rec.get("job_status", "UNKNOWN")
        usage_dict = (rec.get("job_metrics") or {}).get("usage") or {}
        ru_val = usage_dict.get("value")
        qpu_sec = rec.get("qpu_usage_seconds") or usage_dict.get("qpu_charge_time_seconds")
        rnum = int(rec["round"])
        covered_by_round.setdefault(rnum, set())

        if "DONE" not in str(status).upper():
            failed_jobs.append(rec["job_id"])

        isa_d = [p["isa_depth"] for p in rec["pubs"]]
        isa_2d = [p["isa_2q_depth"] for p in rec["pubs"]]
        isa_2g = [p["isa_2q_gates"] for p in rec["pubs"]]
        shots_ok = all(int(p["shots"]) == int(rec["shots_per_circuit"]) for p in rec["pubs"])

        for p in rec["pubs"]:
            tid = int(p["tile_id"])
            if "DONE" in str(status).upper() and int(p["shots"]) == int(rec["shots_per_circuit"]):
                covered_by_round[rnum].update(tile_nodes_map[tid])
            pub_rows.append(
                {
                    "round": rnum,
                    "color_batch": rec["color_batch"],
                    "job_id": rec["job_id"],
                    "tile_id": tid,
                    "n_qubits": p["n_logical_qubits"],
                    "isa_depth": p["isa_depth"],
                    "isa_2q_depth": p["isa_2q_depth"],
                    "isa_2q_gates": p["isa_2q_gates"],
                    "shots": p["shots"],
                    "analytical_expected_energy": p["analytical_expected_energy"],
                    "qpu_mean_energy": p["mean_energy"],
                    "qpu_best_energy": p["best_energy"],
                    "feasible_shot_pct": p["feasible_shot_pct"],
                    "unique_bitstrings": p["unique_bitstrings"],
                }
            )

        job_rows.append(
            {
                "round": rnum,
                "color_batch": rec["color_batch"],
                "backend": rec["backend"],
                "job_id": rec["job_id"],
                "status": status,
                "submitted_utc": rec["submitted_utc"],
                "completed_utc": rec["completed_utc"],
                "circuits": rec["num_circuits"],
                "shots_per_circuit": rec["shots_per_circuit"],
                "shots_verified": shots_ok,
                "mean_isa_depth": round(float(np.mean(isa_d)), 1),
                "mean_isa_2q_depth": round(float(np.mean(isa_2d)), 1),
                "mean_isa_cz_gates": round(float(np.mean(isa_2g)), 1),
                "qpu_seconds": qpu_sec,
                "actual_ru": ru_val,
                "wall_roundtrip_s": round(rec["wall_roundtrip_ms"] / 1000.0, 2),
                "transpile_s": round(rec["transpile_ms"] / 1000.0, 3),
            }
        )

    all_covered = set()
    for s in covered_by_round.values():
        all_covered.update(s)

    total_qpu_sec = sum(float(r["qpu_seconds"] or 0.0) for r in job_rows)
    total_ru = sum(float(r["actual_ru"] or 0.0) for r in job_rows)
    total_wall_s = sum(float(r["wall_roundtrip_s"]) for r in job_rows)

    # Probe RU
    probe_files = list((root / "outputs/ibm_qpu_logs/probe").glob("*.json"))
    probe_ru = 0.0
    probe_sec = 0.0
    if probe_files:
        prec = json.loads(probe_files[0].read_text(encoding="utf-8"))
        probe_ru = float(((prec.get("job_metrics") or {}).get("usage") or {}).get("value") or 0.0)
        probe_sec = float(prec.get("qpu_usage_seconds") or 0.0)

    # Build exact 6-way Motorcycle comparison table
    m_cpu = p3["scenes"]["Motorcycle"]["cpu_sgbm"]
    m_cuda = p3["scenes"]["Motorcycle"]["cuda_sgm"]
    m_sa = p4["scenes"]["Motorcycle"]["classical_sa"]
    m_id = p4["scenes"]["Motorcycle"]["qaoa_ideal"]
    m_ns = p4["scenes"]["Motorcycle"]["qaoa_noisy"]
    m_qpu = p5["scenes"]["Motorcycle"]

    comp_rows = [
        {
            "method": "CPU_StereoSGBM",
            "category": "Classical CPU",
            "regions_qpu": "0 / 221 (N/A)",
            "region_e_init": None,
            "region_e_final": None,
            "raw_mae_px": None,
            "disp_mae_px": m_cpu["metrics"]["disp_mae_px"],
            "bad_2px_pct": m_cpu["metrics"]["bad_2px_pct"],
            "depth_mae_m": m_cpu["metrics"]["depth_mae_m"],
            "pixel_energy_per_px": m_cpu["metrics"]["mean_energy_per_pixel"],
            "wall_total_s": round(m_cpu["timings_ms"]["total_ms"] / 1000.0, 3),
            "opt_time_s": round(m_cpu["timings_ms"]["optimization_ms"] / 1000.0, 3),
            "qpu_time_s": 0.0,
        },
        {
            "method": "CUDA_AD_Census_SGM",
            "category": "Classical CUDA (RTX 3060)",
            "regions_qpu": "0 / 221 (N/A)",
            "region_e_init": None,
            "region_e_final": None,
            "raw_mae_px": None,
            "disp_mae_px": m_cuda["metrics"]["disp_mae_px"],
            "bad_2px_pct": m_cuda["metrics"]["bad_2px_pct"],
            "depth_mae_m": m_cuda["metrics"]["depth_mae_m"],
            "pixel_energy_per_px": m_cuda["metrics"]["mean_energy_per_pixel"],
            "wall_total_s": round(m_cuda["timings_ms"]["total_ms"] / 1000.0, 3),
            "opt_time_s": round(m_cuda["timings_ms"]["optimization_ms"] / 1000.0, 3),
            "qpu_time_s": 0.0,
        },
        {
            "method": "Hybrid_CUDA_ClassicalSA",
            "category": "Classical QUBO (same 24 QUBOs)",
            "regions_qpu": "221 / 221 (Classical SA)",
            "region_e_init": m_sa["region_energy_init"],
            "region_e_final": m_sa["region_energy_final"],
            "raw_mae_px": m_sa["metrics_raw"]["disp_mae_px"],
            "disp_mae_px": m_sa["metrics_refined"]["disp_mae_px"],
            "bad_2px_pct": m_sa["metrics_refined"]["bad_2px_pct"],
            "depth_mae_m": m_sa["metrics_refined"]["depth_mae_m"],
            "pixel_energy_per_px": m_sa["metrics_refined"]["mean_energy_per_pixel"],
            "wall_total_s": round(m_sa["timings_ms"]["total_ms"] / 1000.0, 3),
            "opt_time_s": round(m_sa["timings_ms"]["optimization_ms"] / 1000.0, 3),
            "qpu_time_s": 0.0,
        },
        {
            "method": "Hybrid_CUDA_QAOA_IdealSim",
            "category": "Ideal Qiskit Aer Simulator",
            "regions_qpu": "221 / 221 (Ideal Sim)",
            "region_e_init": m_id["region_energy_init"],
            "region_e_final": m_id["region_energy_final"],
            "raw_mae_px": m_id["metrics_raw"]["disp_mae_px"],
            "disp_mae_px": m_id["metrics_refined"]["disp_mae_px"],
            "bad_2px_pct": m_id["metrics_refined"]["bad_2px_pct"],
            "depth_mae_m": m_id["metrics_refined"]["depth_mae_m"],
            "pixel_energy_per_px": m_id["metrics_refined"]["mean_energy_per_pixel"],
            "wall_total_s": round(m_id["timings_ms"]["total_ms"] / 1000.0, 3),
            "opt_time_s": round(m_id["timings_ms"]["optimization_ms"] / 1000.0, 3),
            "qpu_time_s": 0.0,
        },
        {
            "method": "Hybrid_CUDA_QAOA_NoisySim",
            "category": "Noisy Heron Aer Simulator",
            "regions_qpu": "221 / 221 (Noisy Sim)",
            "region_e_init": m_ns["region_energy_init"],
            "region_e_final": m_ns["region_energy_final"],
            "raw_mae_px": m_ns["metrics_raw"]["disp_mae_px"],
            "disp_mae_px": m_ns["metrics_refined"]["disp_mae_px"],
            "bad_2px_pct": m_ns["metrics_refined"]["bad_2px_pct"],
            "depth_mae_m": m_ns["metrics_refined"]["depth_mae_m"],
            "pixel_energy_per_px": m_ns["metrics_refined"]["mean_energy_per_pixel"],
            "wall_total_s": round(m_ns["timings_ms"]["total_ms"] / 1000.0, 3),
            "opt_time_s": round(m_ns["timings_ms"]["optimization_ms"] / 1000.0, 3),
            "qpu_time_s": 0.0,
        },
        {
            "method": f"Hybrid_IBM_QPU_{m_qpu['backend']}",
            "category": f"REAL IBM QPU ({m_qpu['backend']})",
            "regions_qpu": f"{len(all_covered)} / 221 ({100.0 * len(all_covered) / 221.0:.1f}% REAL QPU)",
            "region_e_init": m_qpu["region_energy_init"],
            "region_e_final": m_qpu["region_energy_final"],
            "raw_mae_px": m_qpu["metrics_raw"]["disp_mae_px"],
            "disp_mae_px": m_qpu["metrics_refined"]["disp_mae_px"],
            "bad_2px_pct": m_qpu["metrics_refined"]["bad_2px_pct"],
            "depth_mae_m": m_qpu["metrics_refined"]["depth_mae_m"],
            "pixel_energy_per_px": m_qpu["metrics_refined"]["mean_energy_per_pixel"],
            "wall_total_s": round(m_qpu["timings_ms"]["total_ms"] / 1000.0, 3),
            "opt_time_s": round(m_qpu["timings_ms"]["optimization_ms"] / 1000.0, 3),
            "qpu_time_s": round(total_qpu_sec, 3),
        },
    ]

    audit = {
        "backend": m_qpu["backend"],
        "total_jobs_motorcycle": len(job_rows),
        "failed_jobs": failed_jobs,
        "total_circuits_motorcycle": len(pub_rows),
        "total_shots_motorcycle": sum(p["shots"] for p in pub_rows),
        "regions_covered_round1": len(covered_by_round.get(1, set())),
        "regions_covered_round2": len(covered_by_round.get(2, set())),
        "regions_covered_overall": len(all_covered),
        "total_regions": 221,
        "coverage_pct": round(100.0 * len(all_covered) / 221.0, 2),
        "motorcycle_qpu_seconds": round(total_qpu_sec, 3),
        "motorcycle_actual_ru": round(total_ru, 6),
        "motorcycle_wall_qpu_roundtrip_s": round(total_wall_s, 2),
        "probe_9q_qpu_seconds": probe_sec,
        "probe_9q_actual_ru": round(probe_ru, 6),
        "combined_qpu_seconds": round(total_qpu_sec + probe_sec, 3),
        "combined_actual_ru": round(total_ru + probe_ru, 6),
        "usage_before": p5.get("usage_before"),
        "usage_after": p5.get("usage_after"),
        "mean_isa_depth": round(float(np.mean([p["isa_depth"] for p in pub_rows])), 1),
        "mean_isa_2q_depth": round(float(np.mean([p["isa_2q_depth"] for p in pub_rows])), 1),
        "mean_isa_2q_gates": round(float(np.mean([p["isa_2q_gates"] for p in pub_rows])), 1),
        "mean_qpu_minus_analytical_energy": round(
            float(np.mean([p["qpu_mean_energy"] - p["analytical_expected_energy"] for p in pub_rows])), 4
        ),
        "jobs": job_rows,
        "comparison_motorcycle_6way": comp_rows,
    }

    out_dir = root / "outputs/phase5_ibm_qpu"
    (out_dir / "qpu_evidence_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(job_rows).to_csv(out_dir / "ibm_qpu_jobs_table.csv", index=False)
    pd.DataFrame(pub_rows).to_csv(out_dir / "ibm_qpu_tiles_table.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out_dir / "motorcycle_6way_comparison.csv", index=False)

    print("=== REAL IBM QPU COVERAGE & EVIDENCE AUDIT ===")
    print(f"Backend: {audit['backend']} | Jobs: {audit['total_jobs_motorcycle']} (failed: {len(failed_jobs)})")
    print(
        f"Coverage: Round 1 = {audit['regions_covered_round1']}/221, "
        f"Round 2 = {audit['regions_covered_round2']}/221, "
        f"Overall = {audit['regions_covered_overall']}/221 ({audit['coverage_pct']}%)"
    )
    print(
        f"Motorcycle QPU usage: {audit['motorcycle_qpu_seconds']}s ({audit['motorcycle_actual_ru']:.6f} RUs) | "
        f"Probe 9q: {probe_sec}s ({probe_ru:.6f} RUs) | Combined: {audit['combined_actual_ru']:.6f} RUs"
    )
    print("\n=== MOTORCYCLE 6-WAY COMPARISON TABLE ===")
    print(pd.DataFrame(comp_rows).to_string(index=False))


if __name__ == "__main__":
    main()
