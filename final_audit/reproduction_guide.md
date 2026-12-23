# Independent Reproduction Guide (`reproduction_guide.md`)

This guide specifies the exact hardware, software, datasets, configurations, random seeds, and commands required to reproduce **every** classical, simulator, real-IBM-QPU, 3D reconstruction, and final-audit result in this repository.

---

## 1. Verified Reference Environment

| Component | Exact Verified Version / Spec |
|---|---|
| Operating System | Windows 11 Pro 64-bit |
| CPU / System RAM | Intel Core i7-12700H (14C/20T), 31.69 GiB RAM |
| GPU / CUDA Architecture | NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` VRAM, Compute Capability `8.6`) |
| CUDA Toolkit / Host Compiler | `nvcc 13.5.79` + MSVC 2022 (`cl.exe 14.44`) |
| Python Environment | Isolated `.venv` — `Python 3.13.5` |
| Core Quantum Stack | `qiskit 2.6.3`, `qiskit-aer 0.18.4`, `qiskit-ibm-runtime 0.53.0` |
| Core Vision / 3D Stack | `opencv-python 5.0.0`, `open3d 0.20.0`, `plotly 7.2.0`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pynvml`, `pytest 9.1.1` |
| Real QPU Backend | IBM Quantum `ibm_kingston` (156-qubit Heron rev 2, `open-instance`, Open Plan) |

---

## 2. Fresh Environment Setup & Native CUDA Compilation

```powershell
# 1. Create isolated Python environment and install pinned dependencies
uv venv .venv --system-site-packages
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .

# 2. Compile Native CUDA DLL (cuda/build/stereo_cuda.dll targeting sm_86)
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1
```

---

## 3. Dataset Acquisition (Middlebury 2014 & ETH3D)

Configured in [`configs/datasets_v2.yaml`](../configs/datasets_v2.yaml) (`target_width = 720`, `D = 80`, exact source URLs and Middlebury CC-BY / academic licenses included):
```powershell
# Downloads & screens candidate Middlebury 2014 scenes into data/raw/middlebury2014/
.venv\Scripts\python.exe scripts/v2_02_dataset_screening.py
```

---

## 4. Offline Reproduction (NO IBM Credentials & ZERO Quantum Quota Required!)

Every classical, CUDA, simulator, replay-from-archived-QPU, 3D reconstruction, and unit-test branch runs **100% offline without IBM Quantum credentials**:

```powershell
# 1. Run complete automated test suite (16 unit, CUDA parity, QUBO exactness & evidence tests)
.venv\Scripts\python.exe -m pytest -v

# 2. Phase 3 formulation & Heron tile-scaling study (25q-56q, p=1 vs p=2, 11 formulations)
.venv\Scripts\python.exe scripts/v2_03_formulation_benchmark.py

# 3. Phase 4 full 4-scene CPU, CUDA, Classical SA, Ideal QAOA & Noisy QAOA validation (seed=42)
.venv\Scripts\python.exe scripts/v2_04_validate_sim_all_scenes.py

# 4. Reproduce ALL Phase 7 6-way depth/disparity/error sheets, dense PLY point clouds,
#    discontinuity-aware meshes, 4-angle renders, interactive WebGL HTMLs & presentation charts
.venv\Scripts\python.exe scripts/v2_06_generate_final_3d_and_charts.py

# 5. Offline hardware evidence audit (validates archived JSONs without network calls)
.venv\Scripts\python.exe scripts/v2_07_audit_v2_hardware.py

# 6. Reproduce Final Audit (Phases 0, 2, 3, 4, 5, 7 — strictly offline, zero IBM calls!)
.venv\Scripts\python.exe final_audit/scripts/audit_00_inventory.py
.venv\Scripts\python.exe final_audit/scripts/audit_02_cuda_benchmark.py
.venv\Scripts\python.exe final_audit/scripts/audit_04_ablation_and_playtable.py
.venv\Scripts\python.exe final_audit/scripts/audit_05_3d_geometry_and_visuals.py
.venv\Scripts\python.exe final_audit/scripts/audit_03_accuracy_and_stats.py

# 7. Interactive Open3D 3D Viewer (rotate, zoom, pan)
.venv\Scripts\python.exe scripts/view_3d.py outputs/v2_recon_3d/Motorcycle_v2_IBM_QPU_pointcloud.ply
.venv\Scripts\python.exe scripts/view_3d.py outputs/v2_recon_3d/Adirondack_v2_IBM_QPU_mesh.ply --mesh
```

---

## 5. IBM Quantum Hardware Branch (Authentication & Quota Requirements)

> **Security Rule:** Credentials must **never** be pasted into source files, configs, scripts, logs, or git history. Always save them locally outside the repository in `~/.qiskit/qiskit-ibm.json`.

```powershell
# 1. Configure local IBM Quantum Platform credentials securely outside the repo
.venv\Scripts\python.exe scripts/00_configure_ibm_local.py

# 2. Read-only live verification of all 58 archived jobs (ZERO RUs spent!)
.venv\Scripts\python.exe scripts/v2_07_audit_v2_hardware.py --live-verify
.venv\Scripts\python.exe final_audit/scripts/audit_01_quantum_live_and_qubo.py

# 3. OPTIONAL — Submit NEW hardware jobs (CONSUMES REAL IBM QUANTUM RUs!)
#    Estimated cost: ~0.04 RU (25q probe) | ~1.04 RU (~70s billed QPU) per full 1,073-region scene.
#    The --reserve-ru guard automatically halts before breaching your reserved quota.
.venv\Scripts\python.exe scripts/v2_05_run_ibm_qpu_v2.py --backend ibm_kingston --probe-only --shots 1024
.venv\Scripts\python.exe scripts/v2_05_run_ibm_qpu_v2.py --backend ibm_kingston --scenes Motorcycle Piano Playtable Adirondack --shots 1024 --reserve-ru 3.5
```

---

## 6. Key Reproducibility Parameters & Random Seeds

- **Authoritative v2 Configuration:** [`configs/experiments_v2.yaml`](../configs/experiments_v2.yaml) (`F8_Hier_221to1073_25q_Huber`, `seed = 42`, coarse `13×17 = 221` 1 round + fine `29×37 = 1,073` 2 rounds, `5×5` 25-qubit tiles, `lam_reg = 0.065`, `tau_smooth = 10.0`, `penalty_type = huber_truncated`, `guided_half_band = 4`, `guided_prior_weight = 0.008`).
- **Common Cost Volume & Energy Parameters:** [`configs/experiments.yaml`](../configs/experiments.yaml) (`lambda_ad = 15.0`, `lambda_census = 20.0`, `lambda_grad = 12.0`, `agg_radius = 3`, `sigma_s = 3.5`, `sigma_c = 18.0`, `lam_pixel = 0.12`, `tau_smooth_pixel = 6.0`, `sigma_color_pixel = 20.0`).
- **Automated Zero-Secret & Deliverable Check:** `.venv\Scripts\python.exe scripts/v2_08_verify_all_deliverables.py`.
