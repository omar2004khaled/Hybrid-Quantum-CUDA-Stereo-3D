"""Phase 0: Complete Repository Discovery, Artifact Integrity Check, and Code Dependency Map.

Read-only inspection of the entire repository; writes strictly to final_audit/data/repository_inventory.json.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import numpy as np
import open3d as o3d


def extract_imports(py_path: Path) -> list[str]:
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return []
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return sorted(mods)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "final_audit" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    skip_dirs = {".git", ".venv", ".uv-cache", "__pycache__", ".pytest_cache", "final_audit"}
    categories: dict[str, list[dict]] = {
        "source_python": [],
        "source_cuda": [],
        "configs": [],
        "scripts_v1": [],
        "scripts_v2": [],
        "tests": [],
        "docs": [],
        "datasets_raw": [],
        "outputs_v1": [],
        "outputs_v2": [],
        "other": [],
    }
    dep_map: dict[str, list[str]] = {}

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in skip_dirs for part in rel.parts):
            continue
        rel_str = rel.as_posix()
        rec = {"path": rel_str, "size_bytes": p.stat().st_size}

        if rel.parts[0] == "src" and p.suffix == ".py":
            rec["imports"] = extract_imports(p)
            dep_map[rel_str] = [m for m in rec["imports"] if m.startswith("stereo_qaoa")]
            categories["source_python"].append(rec)
        elif rel.parts[0] == "cuda":
            categories["source_cuda"].append(rec)
        elif rel.parts[0] == "configs":
            categories["configs"].append(rec)
        elif rel.parts[0] == "scripts" and p.suffix == ".py":
            rec["imports"] = extract_imports(p)
            dep_map[rel_str] = [m for m in rec["imports"] if m.startswith("stereo_qaoa")]
            if p.name.startswith("v2_"):
                categories["scripts_v2"].append(rec)
            else:
                categories["scripts_v1"].append(rec)
        elif rel.parts[0] == "tests":
            if p.suffix == ".py":
                rec["imports"] = extract_imports(p)
                dep_map[rel_str] = [m for m in rec["imports"] if m.startswith("stereo_qaoa")]
            categories["tests"].append(rec)
        elif rel.parts[0] == "docs" or p.name == "README.md":
            categories["docs"].append(rec)
        elif rel.parts[0] == "data":
            categories["datasets_raw"].append(rec)
        elif rel.parts[0] == "outputs":
            if len(rel.parts) > 1 and rel.parts[1].startswith("v2_"):
                categories["outputs_v2"].append(rec)
            else:
                categories["outputs_v1"].append(rec)
        else:
            categories["other"].append(rec)

    # Validate integrity of all v2 .npy and .ply artifacts
    npy_checks = []
    for f in sorted((root / "outputs").rglob("*.npy")):
        arr = np.load(f)
        npy_checks.append({
            "path": f.relative_to(root).as_posix(),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "finite_pct": round(float(np.isfinite(arr).mean() * 100.0), 2),
            "min": round(float(np.nanmin(arr)), 3) if np.isfinite(arr).any() else None,
            "max": round(float(np.nanmax(arr)), 3) if np.isfinite(arr).any() else None,
            "valid": bool(arr.size > 0 and np.isfinite(arr).any()),
        })

    ply_checks = []
    for f in sorted((root / "outputs").rglob("*.ply")):
        is_mesh = "mesh" in f.name
        if is_mesh:
            m = o3d.io.read_triangle_mesh(str(f))
            ply_checks.append({
                "path": f.relative_to(root).as_posix(),
                "type": "mesh",
                "vertices": len(m.vertices),
                "triangles": len(m.triangles),
                "has_vertex_colors": bool(m.has_vertex_colors()),
                "has_vertex_normals": bool(m.has_vertex_normals()),
                "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                "valid": len(m.vertices) > 0 and len(m.triangles) > 0,
            })
        else:
            pcd = o3d.io.read_point_cloud(str(f))
            ply_checks.append({
                "path": f.relative_to(root).as_posix(),
                "type": "pointcloud",
                "points": len(pcd.points),
                "has_colors": bool(pcd.has_colors()),
                "has_normals": bool(pcd.has_normals()),
                "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                "valid": len(pcd.points) > 0 and pcd.has_colors(),
            })

    summary = {
        "counts": {k: len(v) for k, v in categories.items()},
        "authoritative_v1_dirs": [
            "outputs/phase5_ibm_qpu",
            "outputs/ibm_qpu_logs",
            "outputs/benchmarks",
            "outputs/recon_3d",
            "outputs/qaoa_sim",
        ],
        "authoritative_v2_dirs": [
            "outputs/v2_audit",
            "outputs/v2_datasets",
            "outputs/v2_formulation_study",
            "outputs/v2_sim",
            "outputs/v2_ibm_qpu",
            "outputs/v2_benchmarks",
            "outputs/v2_recon_3d",
            "outputs/v2_presentation",
        ],
        "npy_total": len(npy_checks),
        "npy_all_valid": all(x["valid"] for x in npy_checks),
        "ply_total": len(ply_checks),
        "ply_all_valid": all(x["valid"] for x in ply_checks),
        "dependency_map": dep_map,
        "categories": categories,
        "npy_checks": npy_checks,
        "ply_checks": ply_checks,
    }
    (out_dir / "repository_inventory.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== PHASE 0 REPOSITORY INVENTORY ===")
    for k, v in summary["counts"].items():
        print(f"  {k:18s}: {v:4d} files")
    print(f"  NPY integrity     : {sum(x['valid'] for x in npy_checks)}/{len(npy_checks)} valid")
    print(f"  PLY integrity     : {sum(x['valid'] for x in ply_checks)}/{len(ply_checks)} valid")


if __name__ == "__main__":
    main()
