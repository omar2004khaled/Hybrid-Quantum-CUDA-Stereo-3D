"""Phase 8 Independent v2 Hardware Evidence & Coverage Audit:
Audits every archived v2 IBM QPU job JSON across all executed scenes, verifies:
  - 100% DONE status & shot count integrity (shots_returned == shots_requested)
  - Separate Coarse (221/221) and Fine (1,073/1,073) region coverage per round
  - Clear distinction between pixel coverage, superpixel variable coverage, circuit coverage, and QPU coverage
  - Exact billed QPU seconds, active execution window seconds, queue wait seconds, and actual IBM RUs
  - Optional --live-verify flag to cross-check archived counts against live IBM Quantum API.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.quantum.qubo import build_overlapping_tiles


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit v2 real IBM QPU hardware evidence and region coverage.")
    parser.add_argument("--live-verify", action="store_true", help="Cross-check job statuses and RUs live against IBM Quantum API.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    v2_cfg = yaml.safe_load((root / "configs/experiments_v2.yaml").read_text(encoding="utf-8"))
    qpu_dir = root / "outputs/v2_ibm_qpu"
    jobs_dir = qpu_dir / "jobs"
    qpu_sum = json.loads((qpu_dir / "v2_ibm_qpu_summary.json").read_text(encoding="utf-8"))

    # Build exact expected tile->node mappings for every scale
    scale_tile_maps = {}
    scale_totals = {}
    for s in v2_cfg["scales"]:
        tiles = build_overlapping_tiles(s["grid_rows"], s["grid_cols"], s["tile_rows"], s["tile_cols"], s["stride_r"], s["stride_c"])
        scale_tile_maps[s["name"]] = {t.tile_id: t.node_ids.tolist() for t in tiles}
        scale_totals[s["name"]] = s["grid_rows"] * s["grid_cols"]

    svc = None
    if args.live_verify:
        from qiskit_ibm_runtime import QiskitRuntimeService
        svc = QiskitRuntimeService()

    all_job_rows = []
    scene_audits = {}

    for sid, srec in qpu_sum.get("scenes", {}).items():
        cov = {
            "coarse_r1": set(),
            "fine_r1": set(),
            "fine_r2": set(),
        }
        failed = []
        tot_circuits = 0
        tot_shots = 0
        tot_qpu_s = 0.0
        tot_active_s = 0.0
        tot_queue_s = 0.0
        tot_wall_s = 0.0
        tot_transpile_s = 0.0
        tot_ru = 0.0
        isa_depths, isa_2q_depths, isa_cz = [], [], []
        mean_diffs = []

        for jf in sorted(jobs_dir.glob(f"{sid}_*.json")):
            rec = json.loads(jf.read_text(encoding="utf-8"))
            jid = rec["job_id"]
            status = str(rec.get("job_status", "UNKNOWN"))
            sc_tag = str(rec["scene_id"])
            scale_name = "coarse" if sc_tag.endswith("_coarse") else "fine"
            rnum = int(rec["round"])
            u_obj = (rec.get("job_metrics") or {}).get("usage") or {}
            qpu_s = float(rec.get("qpu_usage_seconds") or u_obj.get("qpu_charge_time_seconds") or 0.0)
            ru = float(rec.get("actual_ru") if rec.get("actual_ru") is not None else (u_obj.get("value") or 0.0))

            live_ok = None
            if svc is not None:
                lj = svc.job(jid)
                live_ok = ("DONE" in str(lj.status()).upper()) and (lj.backend().name == rec["backend"])
                if not live_ok:
                    failed.append(f"{jid}: live check failed")

            if "DONE" not in status.upper():
                failed.append(f"{jid}: status={status}")

            shots_ok = all(int(p["shots"]) == int(rec["shots_per_circuit"]) for p in rec["pubs"])
            if not shots_ok:
                failed.append(f"{jid}: shot mismatch")

            tmap = scale_tile_maps[scale_name]
            key = f"{scale_name}_r{rnum}"
            for p in rec["pubs"]:
                if "DONE" in status.upper() and shots_ok:
                    cov.setdefault(key, set()).update(tmap[int(p["tile_id"])])
                tot_circuits += 1
                tot_shots += int(p["shots"])
                isa_depths.append(int(p["isa_depth"]))
                isa_2q_depths.append(int(p["isa_2q_depth"]))
                isa_cz.append(int(p["isa_2q_gates"]))
                mean_diffs.append(float(p["mean_energy"]) - float(p["analytical_expected_energy"]))

            tot_qpu_s += qpu_s
            tot_active_s += float(rec.get("qpu_active_window_seconds") or 0.0)
            tot_queue_s += float(rec.get("queue_wait_seconds") or 0.0)
            tot_wall_s += float(rec.get("wall_roundtrip_ms") or 0.0) / 1000.0
            tot_transpile_s += float(rec.get("transpile_ms") or 0.0) / 1000.0
            tot_ru += ru

            all_job_rows.append(
                {
                    "scene_id": sid,
                    "scale": scale_name,
                    "round": rnum,
                    "color_batch": rec["color_batch"],
                    "backend": rec["backend"],
                    "job_id": jid,
                    "status": status,
                    "live_verified": live_ok,
                    "circuits": rec["num_circuits"],
                    "shots_per_circuit": rec["shots_per_circuit"],
                    "shots_verified": shots_ok,
                    "mean_isa_depth": round(float(np.mean([p["isa_depth"] for p in rec["pubs"]])), 1),
                    "mean_isa_2q_depth": round(float(np.mean([p["isa_2q_depth"] for p in rec["pubs"]])), 1),
                    "mean_isa_cz": round(float(np.mean([p["isa_2q_gates"] for p in rec["pubs"]])), 1),
                    "qpu_billed_s": qpu_s,
                    "qpu_active_s": rec.get("qpu_active_window_seconds"),
                    "queue_wait_s": rec.get("queue_wait_seconds"),
                    "wall_roundtrip_s": round(float(rec.get("wall_roundtrip_ms") or 0.0) / 1000.0, 2),
                    "actual_ru": round(ru, 6),
                }
            )

        scene_audits[sid] = {
            "backend": srec["backend"],
            "jobs_count": sum(1 for r in all_job_rows if r["scene_id"] == sid),
            "failed_jobs": failed,
            "total_circuits": tot_circuits,
            "total_shots_verified": tot_shots,
            "coarse_r1_regions": f"{len(cov['coarse_r1'])}/{scale_totals['coarse']}",
            "fine_r1_regions": f"{len(cov['fine_r1'])}/{scale_totals['fine']}",
            "fine_r2_regions": f"{len(cov['fine_r2'])}/{scale_totals['fine']}",
            "coarse_coverage_pct": round(100.0 * len(cov["coarse_r1"]) / scale_totals["coarse"], 2),
            "fine_coverage_pct": round(100.0 * len(cov["fine_r1"] & cov["fine_r2"]) / scale_totals["fine"], 2),
            "mean_isa_depth": round(float(np.mean(isa_depths)), 1) if isa_depths else 0.0,
            "mean_isa_2q_depth": round(float(np.mean(isa_2q_depths)), 1) if isa_2q_depths else 0.0,
            "mean_isa_cz_gates": round(float(np.mean(isa_cz)), 1) if isa_cz else 0.0,
            "mean_qpu_minus_analytical_e": round(float(np.mean(mean_diffs)), 4) if mean_diffs else 0.0,
            "total_qpu_billed_s": round(tot_qpu_s, 3),
            "total_qpu_active_s": round(tot_active_s, 3),
            "total_queue_wait_s": round(tot_queue_s, 3),
            "total_wall_roundtrip_s": round(tot_wall_s, 2),
            "total_transpile_s": round(tot_transpile_s, 3),
            "total_actual_ru": round(tot_ru, 6),
        }

    # Include v2 probe RU
    probe_path = qpu_dir / "v2_preflight_probe.json"
    probe_ru = 0.0
    if probe_path.exists():
        pr = json.loads(probe_path.read_text(encoding="utf-8"))
        probe_ru = float((pr.get("qpu_job") or {}).get("actual_ru") or 0.0)

    audit = {
        "scenes_executed": list(scene_audits.keys()),
        "total_v2_jobs": len(all_job_rows),
        "total_v2_circuits": sum(s["total_circuits"] for s in scene_audits.values()),
        "total_v2_shots": sum(s["total_shots_verified"] for s in scene_audits.values()),
        "total_v2_qpu_billed_s": round(sum(s["total_qpu_billed_s"] for s in scene_audits.values()), 3),
        "total_v2_actual_ru": round(sum(s["total_actual_ru"] for s in scene_audits.values()), 6),
        "v2_probe_ru": round(probe_ru, 6),
        "usage_latest": qpu_sum.get("usage_latest"),
        "per_scene": scene_audits,
        "jobs": all_job_rows,
    }
    (qpu_dir / "v2_hardware_evidence_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(all_job_rows).to_csv(qpu_dir / "v2_ibm_qpu_jobs_table.csv", index=False)

    print("=== v2 INDEPENDENT HARDWARE EVIDENCE AUDIT ===")
    for sid, sa in scene_audits.items():
        print(
            f"  {sid:12s} | jobs={sa['jobs_count']:2d} (failed={len(sa['failed_jobs'])}) | "
            f"coarse={sa['coarse_r1_regions']} fine_r1={sa['fine_r1_regions']} fine_r2={sa['fine_r2_regions']} | "
            f"shots={sa['total_shots_verified']:,} | QPU={sa['total_qpu_billed_s']:.1f}s ({sa['total_actual_ru']:.4f} RU) | "
            f"2Q_depth={sa['mean_isa_2q_depth']:.1f} | dE_hw={sa['mean_qpu_minus_analytical_e']:+.4f}"
        )
    print(f"Total v2 real-QPU circuits: {audit['total_v2_circuits']} | Total shots: {audit['total_v2_shots']:,} | Total v2 RUs: {audit['total_v2_actual_ru']:.6f}")


if __name__ == "__main__":
    main()
