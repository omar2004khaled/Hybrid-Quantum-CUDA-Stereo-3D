# Supplementary Reproduction Instructions

**Project:** Hybrid Quantum–CUDA Stereo 3D Reconstruction  
**Author:** Omar Khaled Hussein (Student ID: 22010962), Alexandria University  
**Authoritative Verification Baseline:** `final_audit/` (0.000000 px metric recalculation parity, 0.0 px archived QPU replay parity, 18/18 passing pytest tests, 0 secret leaks).

---

## 1. Contents of `final_submission/supplementary/`

### Audited Machine-Readable Tables (`tables/`)
- `final_benchmark_results.csv` — Master 24-row (4 scenes × 6 methods) audited benchmark table (disparity MAE/RMSE/Bad-1/2/3, non-occ/left-occ/boundary MAE, depth MAE, multi-seed 95% CIs, MRF energy, 3D Chamfer/F-score, timings, VRAM, IBM RUs).
- `phase3_recalculated_metrics.csv` — Independent raw-PFM recalculation check across all 24 scene-method pairs.
- `phase5_3d_geometry_metrics.csv` — Full 3D Accuracy, Completeness, Chamfer $L_1$/$L_2$, and F-score @ 10/20/50 mm against Middlebury 2014 Ground-Truth 3D clouds.
- `phase5_mesh_topology_audit.csv` — 16-mesh topology audit (vertices, triangles, max edge, 0 bridging triangles > 10 cm, 0 degenerate triangles, 100% edge-manifold).
- `tile_scaling_study.csv` — IBM Heron R2 (`FakeKingston`) tile-scaling study from 25q to 56q ($p=1$ vs $p=2$).
- `formulation_ablation.csv` — 11-formulation v1-to-v2 evolution study on `Motorcycle`.

### Selected Publication Visuals (`visuals/`)
- `fig_architecture.png` — Complete three-tier CPU / Native CUDA / Real IBM QPU system architecture.
- `fig_v1_vs_v2_breakthrough.png` — v1 (221 regions) to v2 (1,073 regions) −38.5% MAE progression.
- `fig_cuda_performance.png` — Synchronized 10-rep CUDA vs. CPU speedup and timing breakdown.
- `fig_ablation_and_stats.png` — Controlled A–G ablation and paired Wilcoxon significance summary.
- `fig_runtime_and_ru_budget.png` — Fair 12-stage runtime decomposition and verified 58-job IBM RU ledger.
- `fig_playtable_diagnosis.png` — Spatial root-cause analysis of `Playtable` and zero-RU local fix.
- `{Motorcycle,Adirondack,Piano,Playtable}_uniform_3d_comparison_sheet.png` — Ground-Truth-anchored uniform-camera 3D comparison sheets (Front, Side-Oblique, Elevated-Oblique).

---

## 2. Exact Environment Setup & Offline Reproduction (No IBM Credentials Required)

```powershell
# 1. Create isolated Python 3.13 virtual environment & install pinned packages
uv venv .venv --system-site-packages
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .

# 2. Build Native CUDA DLL (cuda/build/stereo_cuda.dll targeting sm_86 on RTX 3060)
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1

# 3. Download Middlebury 2014 scenes (respecting Middlebury CC-BY 4.0 / Academic license; not redistributed in git)
.venv\Scripts\python.exe scripts/v2_02_dataset_screening.py

# 4. Run full automated verification suite (18/18 tests: CUDA parity, QUBO exactness, QPU replay, security)
.venv\Scripts\python.exe -m pytest -v

# 5. Reproduce 4-scene CPU, CUDA, Classical SA, Ideal QAOA, and Noisy QAOA benchmarks (seed=42)
.venv\Scripts\python.exe scripts/v2_04_validate_sim_all_scenes.py

# 6. Reproduce all 3D point clouds, meshes, 4-angle renders, and comparison sheets
.venv\Scripts\python.exe scripts/v2_06_generate_final_3d_and_charts.py

# 7. Reproduce independent final audit (strictly offline, zero IBM quota spent)
.venv\Scripts\python.exe final_audit/scripts/audit_00_inventory.py
.venv\Scripts\python.exe final_audit/scripts/audit_02_cuda_benchmark.py
.venv\Scripts\python.exe final_audit/scripts/audit_04_ablation_and_playtable.py
.venv\Scripts\python.exe final_audit/scripts/audit_05_3d_geometry_and_visuals.py
.venv\Scripts\python.exe final_audit/scripts/audit_03_accuracy_and_stats.py

# 8. Open interactive 3D Open3D viewer (rotate, zoom, pan)
.venv\Scripts\python.exe scripts/view_3d.py outputs/v2_recon_3d/Adirondack_v2_IBM_QPU_mesh.ply --mesh
```

---

## 3. IBM Quantum Hardware Branch (Optional — Requires Local IBM Account)

Store IBM Quantum Platform credentials **strictly outside the repository** in `~/.qiskit/qiskit-ibm.json`:

```powershell
# Configure credentials interactively (never commit secrets!)
.venv\Scripts\python.exe scripts/00_configure_ibm_local.py

# Read-only live verification of all 58 archived jobs (0.000000 RUs consumed)
.venv\Scripts\python.exe final_audit/scripts/audit_01_quantum_live_and_qubo.py

# Optional NEW hardware submission (~1.043 RUs / scene; protected by --reserve-ru)
.venv\Scripts\python.exe scripts/v2_05_run_ibm_qpu_v2.py --backend ibm_kingston --probe-only --shots 1024
```

---

## 4. Rebuilding the Academic Report & Presentation

```powershell
# Regenerate all 31 publication figures
.venv\Scripts\python.exe final_submission/scripts/build_publication_figures.py

# Recompile LaTeX PDF report
cd final_submission\report
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
Copy-Item -Force main.pdf research_report.pdf

# Rebuild 20-slide PowerPoint presentation + speaker script
cd ..\..
.venv\Scripts\python.exe final_submission/presentation/build_presentation.py
```
