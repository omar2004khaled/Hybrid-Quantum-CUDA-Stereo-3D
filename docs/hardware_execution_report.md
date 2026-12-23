# Real IBM Quantum Hardware Execution & Evidence Report (`hardware_execution_report.md`)

This document provides the complete, independently live-verified audit of every real gate-based quantum hardware job executed in this project across both the **preserved v1 baseline** (`221` superpixels on `Motorcycle`) and the **upgraded v2 hierarchical multi-scene suite** (`221 → 1,073` fine superpixels across all 4 selected Middlebury 2014 scenes: `Motorcycle`, `Piano`, `Playtable`, and `Adirondack`).

All jobs executed on **IBM Quantum `ibm_kingston`** (156-physical-qubit Heron rev 2 superconducting processor, heavy-hex topology, native gate set `{cz, id, rz, sx, x}`) via `qiskit 2.6.3` and `qiskit-ibm-runtime 0.53.0` (`SamplerV2`), authenticated exclusively using local credentials stored outside this repository (`~/.qiskit/qiskit-ibm.json`). **Zero simulator results were ever substituted for hardware measurements, and zero paid usage was triggered.**

---

## 1. Executive Hardware Summary & Exact IBM Open Plan Quota Ledger

| Campaign | Scope | Backend | Jobs (`DONE`/Total) | Circuits | Verified Shots | Billed QPU Time | Actual IBM RUs |
|---|---|---|---:|---:|---:|---:|---:|
| **v1 Preflight Probe** | `3×3` (9q) real stereo tile (`Motorcycle`) | `ibm_kingston` | 1 / 1 | 1 | 512 | 3.0 s | `0.037275` |
| **v1 Baseline Full-Image** | `Motorcycle` (`13×17 = 221` regs, 2r) | `ibm_kingston` | 8 / 8 | 24 | 24,576 | 28.0 s | `0.388644` |
| **v2 Preflight Probe** | `5×5` (25q) fine-scale tile (`Motorcycle`) | `ibm_kingston` | 1 / 1 | 1 | 1,024 | 3.0 s | `0.039574` |
| **v2 Full-Image Scene 1** | `Motorcycle` (`221 → 1,073` fine regs) | `ibm_kingston` | 12 / 12 | 138 | 141,312 | 70.0 s | `1.042911` |
| **v2 Full-Image Scene 2** | `Piano` (`221 → 1,073` fine regs) | `ibm_kingston` | 12 / 12 | 138 | 141,312 | 70.0 s | `1.043566` |
| **v2 Full-Image Scene 3** | `Playtable` (`221 → 1,073` fine regs) | `ibm_kingston` | 12 / 12 | 138 | 141,312 | 70.0 s | `1.043904` |
| **v2 Full-Image Scene 4** | `Adirondack` (`221 → 1,073` fine regs) | `ibm_kingston` | 12 / 12 | 138 | 141,312 | 70.0 s | `1.043030` |
| **Project Grand Total** | **All v1 + v2 Real Hardware Runs** | **`ibm_kingston`** | **58 / 58 (100%)** | **578** | **591,360** | **314.0 s** | **`4.638904`** |
| **Remaining Free Reserve** | IBM Open Plan (`600 s` / `10.0 RUs`) | `open-instance` | — | — | — | **286.0 s** | **`5.361096` (53.6%)** |

> **Exact Accounting Verification:** `0.037275 + 0.388644 + 0.039574 + 1.042911 + 1.043566 + 1.043904 + 1.043030 = 4.638904 RUs` (`314 s`), matching IBM Quantum's live `service.usage()` response (`usage_consumed_ru: 4.638904`, `usage_consumed_seconds: 314`, `usage_remaining_ru: 5.361096`, `usage_limit_reached: false`) to **6 decimal places**.

---

## 2. Explicit Coverage Distinction (Scientific Transparency)

To avoid any ambiguity between pixel-level and region-level quantum optimization, we report all four coverage dimensions separately for every v2 scene:

| Coverage Dimension | Exact Value per v2 Scene | Meaning |
|---|---|---|
| **Superpixel Variable Coverage** | **Coarse:** `221 / 221` (100.0%)<br>**Fine R1:** `1,073 / 1,073` (100.0%)<br>**Fine R2:** `1,073 / 1,073` (100.0%) | Every single optimization variable in both hierarchical levels was included in at least one completed `ibm_kingston` 25-qubit QAOA tile (overlapping interior nodes participated in up to 4 tiles per round). |
| **Pixel Participation (via Superpixel Support)** | `100.0%` of image pixels (`~349,920–357,840 px`) belong to an optimized coarse & fine superpixel | Pixels are NOT directly mapped 1-to-1 to qubits (which would require ~350,000 qubits). Each fine superpixel represents ~325 image pixels (`~18×18 px`), followed by documented narrow-band CUDA subpixel refinement (`±4 px`) applied identically to Classical SA, Ideal QAOA, Noisy QAOA, and Real IBM QPU. |
| **Circuit Coverage** | **`138 / 138` (100.0%) per scene** (`552 / 552` across 4 scenes) | `12` coarse `5×5` tiles (Round 1) + `63` fine `5×5` tiles (Round 1) + `63` fine `5×5` tiles (Round 2). Zero skipped or simulated fallback circuits. |
| **QPU Execution & Shot Coverage** | **`12 / 12` DONE jobs**, **`141,312 / 141,312` shots** per scene (`565,248` total across 4 scenes) | Every PUB returned exactly `1,024 / 1,024` measured bitstrings (`100.0%` feasible under Binary Fusion-Move) and was independently re-verified via `QiskitRuntimeService().job(job_id)` (`scripts/v2_07_audit_v2_hardware.py --live-verify`). |

---

## 3. Preflight Validation & Transpiled ISA Analysis

### 3.1 v2 25-Qubit Fine-Scale Hardware Probe (`dclhace3bgfs73drsdi0`)
Before launching any full-image v2 scene, we transpiled 6 representative fine-scale `5×5` (25-qubit) `Motorcycle` tiles to `ibm_kingston` (`optimization_level=3`) and executed a 1-circuit live probe (`outputs/v2_ibm_qpu/v2_preflight_probe.json`):
- **6-Tile Preflight ISA Estimate:** Mean ISA depth `108.2` (max `130`), mean 2Q CZ depth `37.2` (max `44`), mean CZ gate count `173.5`, transpile wall time `0.809 s`.
- **Live Probe Job `dclhace3bgfs73drsdi0` (`Motorcycle_v2_probe_25q`):**
  - Status: `DONE` on `ibm_kingston` (`1,024 / 1,024` shots, ISA depth `142`, 2Q depth `48`, `177` CZ gates).
  - Timing & Cost: Billed QPU `3.0 s` (`0.039574 RUs`), active window `11.56 s`, queue wait `1.20 s`, wall roundtrip `14.55 s`.
  - Optimization Parity: `e_stay = 7.258553`, Classical SA `7.258553`, Ideal Aer `7.258553` (mean `8.4032`), Noisy Aer `7.258553` (mean `8.6615`), **Real `ibm_kingston` QPU `7.258553` (mean `8.9974`)** — exact optimum matched!

### 3.2 Per-Scene ISA Circuit Complexity, Hardware Fidelity & Separated Timing Breakdown

Data sourced directly from [`outputs/v2_ibm_qpu/v2_hardware_evidence_audit.json`](../outputs/v2_ibm_qpu/v2_hardware_evidence_audit.json):

| Scene | Jobs (`DONE`) | Circuits | Mean ISA Depth | Mean 2Q Depth | Mean CZ Gates | Mean $\Delta E_{\text{hw}}$ (QPU − Exact Analytical) | Transpile Time | Queue Wait | QPU Billed Time | QPU Active Window | Cloud Roundtrip Wall | Actual RUs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Motorcycle** | 12 / 12 | 138 | 44.3 | 12.1 | 41.0 | `+0.0669` | 4.33 s | 15.81 s | 70.0 s | 136.01 s | 197.08 s | `1.042911` |
| **Piano** | 12 / 12 | 138 | 51.9 | 14.8 | 51.4 | `+0.0707` | 2.88 s | 16.04 s | 70.0 s | 163.45 s | 215.25 s | `1.043566` |
| **Playtable** | 12 / 12 | 138 | 55.4 | 16.2 | 57.6 | `+0.0923` | 3.45 s | 17.19 s | 70.0 s | 100.77 s | 155.96 s | `1.043904` |
| **Adirondack** | 12 / 12 | 138 | 46.1 | 12.6 | 43.1 | `+0.0776` | 10.98 s | 17.09 s | 70.0 s | 92.37 s | 144.74 s | `1.043030` |

**Key Hardware Insight:** Notice why mean ISA 2Q depth across the full hierarchical run is remarkably compact (`12.1–16.2` overall, dropping from `~29–35` in Coarse Round 1 to `~16–24` in Fine Round 1 and `~4–7` in Fine Round 2): as disparity assignments converge across coarse-to-fine rounds, tiles where $d_r^{(0)} = d_r^{(1)}$ naturally drop zero-coupling ZZ terms before transpilation, keeping real Heron hardware noise minimal (`\Delta E_{\text{hw}} = +0.067 \text{ to } +0.092` energy units above the noiseless exact analytical expectation!).

---

## 4. Complete Live-Verified IBM Job Registry (All 48 v2 Jobs + 2 Probes + 8 v1 Jobs)

Machine-readable CSV with per-job metrics: [`outputs/v2_ibm_qpu/v2_ibm_qpu_jobs_table.csv`](../outputs/v2_ibm_qpu/v2_ibm_qpu_jobs_table.csv). Full raw measurement bitstrings (`all_counts`) for every PUB are archived in [`outputs/v2_ibm_qpu/jobs/`](../outputs/v2_ibm_qpu/jobs/) and [`outputs/ibm_qpu_logs/`](../outputs/ibm_qpu_logs/).

### 4.1 v2 `Motorcycle` (`12/12 DONE`, `138` circuits, `141,312` shots, `1.042911 RUs`)

| Scale | Round | Batch | IBM Job ID | Status (Live) | Circuits | Mean ISA Depth / 2Q / CZ | Billed QPU | Queue | Wall | Actual RU |
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|
| coarse | 1 | 0 | `dclhaoks3rfc73bdo4t0` | DONE (verified) | 4 | 83.8 / 27.0 / 139.5 | 4.0 s | 1.56 s | 8.63 s | 0.053158 |
| coarse | 1 | 1 | `dclhaqsf4m3s73chmvt0` | DONE (verified) | 4 | 95.8 / 32.0 / 140.2 | 4.0 s | 1.04 s | 8.49 s | 0.053192 |
| coarse | 1 | 2 | `dclhat4f4m3s73chmvvg` | DONE (verified) | 2 | 82.0 / 27.0 / 144.5 | 3.0 s | 1.21 s | 7.33 s | 0.044077 |
| coarse | 1 | 3 | `dclhavpkg2os73enrekg` | DONE (verified) | 2 | 90.0 / 30.0 / 127.0 | 3.0 s | 1.37 s | 7.91 s | 0.044086 |
| fine | 1 | 0 | `dclhb3sf4m3s73chn070` | DONE (verified) | 20 | 58.9 / 17.2 / 54.2 | 8.0 s | 1.37 s | 52.80 s | 0.125458 |
| fine | 1 | 1 | `dclhbhcs3rfc73bdo5mg` | DONE (verified) | 16 | 56.8 / 15.9 / 50.9 | 7.0 s | 1.19 s | 18.76 s | 0.107334 |
| fine | 1 | 2 | `dclhbmm3bgfs73drsf2g` | DONE (verified) | 15 | 57.5 / 16.7 / 54.7 | 7.0 s | 1.34 s | 17.35 s | 0.102831 |
| fine | 1 | 3 | `dclhbqpkg2os73enrfgg` | DONE (verified) | 12 | 54.0 / 15.8 / 54.8 | 6.0 s | 1.39 s | 12.39 s | 0.089239 |
| fine | 2 | 0 | `dclhbucs3rfc73bdo64g` | DONE (verified) | 20 | 23.9 / 4.7 / 9.3 | 8.0 s | 1.20 s | 15.24 s | 0.125019 |
| fine | 2 | 1 | `dclhc2kf4m3s73chn1c0` | DONE (verified) | 16 | 25.4 / 5.2 / 12.9 | 7.0 s | 1.61 s | 15.27 s | 0.107030 |
| fine | 2 | 2 | `dclhc6m3bgfs73drsfk0` | DONE (verified) | 15 | 21.2 / 4.0 / 8.3 | 7.0 s | 1.19 s | 19.75 s | 0.102493 |
| fine | 2 | 3 | `dclhcbss3rfc73bdo6jg` | DONE (verified) | 12 | 21.2 / 4.1 / 8.4 | 6.0 s | 1.33 s | 13.16 s | 0.088994 |

### 4.2 v2 `Piano` (`12/12 DONE`, `138` circuits, `141,312` shots, `1.043566 RUs`)

| Scale | Round | Batch | IBM Job ID | Status (Live) | Circuits | Mean ISA Depth / 2Q / CZ | Billed QPU | Queue | Wall | Actual RU |
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|
| coarse | 1 | 0 | `dclhctpkg2os73enrglg` | DONE (verified) | 4 | 109.5 / 38.2 / 163.8 | 4.0 s | 1.59 s | 81.22 s | 0.053232 |
| coarse | 1 | 1 | `dclhdicf4m3s73chn2tg` | DONE (verified) | 4 | 103.0 / 34.2 / 145.0 | 4.0 s | 1.16 s | 8.28 s | 0.053209 |
| coarse | 1 | 2 | `dclhdk9kg2os73enrhd0` | DONE (verified) | 2 | 97.0 / 33.5 / 156.0 | 3.0 s | 1.26 s | 7.33 s | 0.044098 |
| coarse | 1 | 3 | `dclhdmcf4m3s73chn330` | DONE (verified) | 2 | 105.0 / 34.5 / 144.0 | 3.0 s | 1.41 s | 7.10 s | 0.044105 |
| fine | 1 | 0 | `dclhdpss3rfc73bdo81g` | DONE (verified) | 20 | 67.8 / 20.5 / 79.2 | 8.0 s | 1.48 s | 16.25 s | 0.125574 |
| fine | 1 | 1 | `dclhdu9kg2os73enrhpg` | DONE (verified) | 16 | 60.9 / 17.6 / 59.6 | 7.0 s | 1.28 s | 14.13 s | 0.107380 |
| fine | 1 | 2 | `dclhe24s3rfc73bdo8c0` | DONE (verified) | 15 | 69.9 / 21.1 / 73.5 | 7.0 s | 1.25 s | 14.00 s | 0.102952 |
| fine | 1 | 3 | `dclhe5pkg2os73enri7g` | DONE (verified) | 12 | 60.9 / 17.6 / 63.4 | 6.0 s | 1.15 s | 12.21 s | 0.089285 |
| fine | 2 | 0 | `dclhe9e3bgfs73drsi4g` | DONE (verified) | 20 | 27.9 / 6.0 / 13.3 | 8.0 s | 1.18 s | 14.91 s | 0.125066 |
| fine | 2 | 1 | `dclhedcf4m3s73chn430` | DONE (verified) | 16 | 27.0 / 5.8 / 11.4 | 7.0 s | 1.53 s | 14.11 s | 0.107046 |
| fine | 2 | 2 | `dclhegss3rfc73bdo92g` | DONE (verified) | 15 | 31.9 / 7.3 / 15.2 | 7.0 s | 1.36 s | 13.73 s | 0.102585 |
| fine | 2 | 3 | `dclhekhkg2os73enriqg` | DONE (verified) | 12 | 27.4 / 5.8 / 15.0 | 6.0 s | 1.40 s | 11.99 s | 0.089034 |

### 4.3 v2 `Playtable` (`12/12 DONE`, `138` circuits, `141,312` shots, `1.043904 RUs`)

| Scale | Round | Batch | IBM Job ID | Status (Live) | Circuits | Mean ISA Depth / 2Q / CZ | Billed QPU | Queue | Wall | Actual RU |
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|
| coarse | 1 | 0 | `dclheo9kg2os73enrivg` | DONE (verified) | 4 | 95.5 / 31.0 / 147.8 | 4.0 s | 1.62 s | 18.35 s | 0.053184 |
| coarse | 1 | 1 | `dclhet1kg2os73enrj6g` | DONE (verified) | 4 | 95.0 / 31.2 / 142.5 | 4.0 s | 1.63 s | 9.18 s | 0.053188 |
| coarse | 1 | 2 | `dclhevhkg2os73enrjc0` | DONE (verified) | 2 | 89.0 / 29.5 / 118.5 | 3.0 s | 1.26 s | 7.18 s | 0.044084 |
| coarse | 1 | 3 | `dclhf263bgfs73drsj60` | DONE (verified) | 2 | 77.5 / 24.5 / 108.5 | 3.0 s | 1.56 s | 7.80 s | 0.044069 |
| fine | 1 | 0 | `dclhf54f4m3s73chn5e0` | DONE (verified) | 20 | 76.8 / 24.4 / 89.3 | 8.0 s | 1.30 s | 16.25 s | 0.125710 |
| fine | 1 | 1 | `dclhf9kf4m3s73chn5o0` | DONE (verified) | 16 | 77.5 / 24.6 / 96.0 | 7.0 s | 1.54 s | 14.51 s | 0.107576 |
| fine | 1 | 2 | `dclhfdkf4m3s73chn5t0` | DONE (verified) | 15 | 77.9 / 24.3 / 89.2 | 7.0 s | 1.57 s | 14.14 s | 0.103028 |
| fine | 1 | 3 | `dclhfhcs3rfc73bdoasg` | DONE (verified) | 12 | 72.4 / 22.3 / 74.6 | 6.0 s | 1.19 s | 12.18 s | 0.089381 |
| fine | 2 | 0 | `dclhfku3bgfs73drsk70` | DONE (verified) | 20 | 29.6 / 6.4 / 15.2 | 8.0 s | 1.80 s | 15.87 s | 0.125083 |
| fine | 2 | 1 | `dclhfp1kg2os73enrkog` | DONE (verified) | 16 | 30.8 / 6.8 / 13.1 | 7.0 s | 1.33 s | 14.17 s | 0.107076 |
| fine | 2 | 2 | `dclhfssf4m3s73chn6hg` | DONE (verified) | 15 | 24.2 / 4.9 / 11.7 | 7.0 s | 1.15 s | 14.03 s | 0.102519 |
| fine | 2 | 3 | `dclhg09kg2os73enrl1g` | DONE (verified) | 12 | 23.8 / 4.4 / 7.4 | 6.0 s | 1.24 s | 12.31 s | 0.089006 |

### 4.4 v2 `Adirondack` (`12/12 DONE`, `138` circuits, `141,312` shots, `1.043030 RUs`)

| Scale | Round | Batch | IBM Job ID | Status (Live) | Circuits | Mean ISA Depth / 2Q / CZ | Billed QPU | Queue | Wall | Actual RU |
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|
| coarse | 1 | 0 | `dclhg4cf4m3s73chn70g` | DONE (verified) | 4 | 93.2 / 29.8 / 143.8 | 4.0 s | 1.35 s | 8.13 s | 0.053178 |
| coarse | 1 | 1 | `dclhg6e3bgfs73drsl0g` | DONE (verified) | 4 | 98.2 / 31.8 / 139.8 | 4.0 s | 1.25 s | 8.27 s | 0.053191 |
| coarse | 1 | 2 | `dclhg8ks3rfc73bdobtg` | DONE (verified) | 2 | 92.0 / 30.0 / 143.5 | 3.0 s | 1.53 s | 7.66 s | 0.044088 |
| coarse | 1 | 3 | `dclhgam3bgfs73drsld0` | DONE (verified) | 2 | 84.0 / 27.0 / 132.5 | 3.0 s | 1.41 s | 6.94 s | 0.044074 |
| fine | 1 | 0 | `dclhge4s3rfc73bdocb0` | DONE (verified) | 20 | 52.0 / 14.8 / 53.5 | 8.0 s | 1.12 s | 16.02 s | 0.125375 |
| fine | 1 | 1 | `dclhgkcf4m3s73chn83g` | DONE (verified) | 16 | 58.2 / 16.4 / 57.7 | 7.0 s | 1.95 s | 14.48 s | 0.107349 |
| fine | 1 | 2 | `dclhgoe3bgfs73drsmc0` | DONE (verified) | 15 | 57.3 / 16.3 / 50.7 | 7.0 s | 1.33 s | 13.81 s | 0.102822 |
| fine | 1 | 3 | `dclhgs1kg2os73enrmmg` | DONE (verified) | 12 | 53.6 / 15.0 / 56.2 | 6.0 s | 1.29 s | 12.02 s | 0.089230 |
| fine | 2 | 0 | `dclhgvkf4m3s73chn8h0` | DONE (verified) | 20 | 29.9 / 6.7 / 15.3 | 8.0 s | 1.31 s | 16.32 s | 0.125090 |
| fine | 2 | 1 | `dclhh3ss3rfc73bdodag` | DONE (verified) | 16 | 27.9 / 5.9 / 11.8 | 7.0 s | 1.20 s | 13.94 s | 0.107053 |
| fine | 2 | 2 | `dclhh7e3bgfs73drsmsg` | DONE (verified) | 15 | 27.7 / 6.1 / 11.7 | 7.0 s | 1.89 s | 15.23 s | 0.102550 |
| fine | 2 | 3 | `dclhhb9kg2os73enrnbg` | DONE (verified) | 12 | 26.2 / 5.8 / 14.1 | 6.0 s | 1.46 s | 11.92 s | 0.089030 |

### 4.5 Preserved v1 Baseline Jobs (`9/9 DONE`, Independently Re-Verified Bit-for-Bit)
Full v1 forensic re-verification (all 25 PUBs bit-for-bit count-matched against live IBM Quantum): [`docs/forensic_audit_report.md`](forensic_audit_report.md) and [`docs/phase5_ibm_qpu_report.md`](phase5_ibm_qpu_report.md).
- Probe (9q): `dclglh4f4m3s73chm82g` (`0.037275 RUs`, `3.0 s`)
- `Motorcycle` Round 1 (`b0..b3`): `dclglr63bgfs73drqq2g`, `dclglvm3bgfs73drqq90`, `dclgm4e3bgfs73drqqdg`, `dclgm963bgfs73drqqh0`
- `Motorcycle` Round 2 (`b0..b3`): `dclgmdu3bgfs73drqqkg`, `dclgmi4f4m3s73chm95g`, `dclgmm9kg2os73enqijg`, `dclgmqm3bgfs73drqr1g` (`0.388644 RUs`, `28.0 s`).

---

## 5. Independent Re-Verification Command

Any researcher with access to the IBM Quantum instance can re-verify all 48 v2 jobs and coverage mappings directly against IBM Quantum Cloud:
```powershell
.venv\Scripts\python.exe scripts/v2_07_audit_v2_hardware.py --live-verify
.venv\Scripts\python.exe -m pytest tests/test_ibm_qpu_evidence.py tests/test_v2_ibm_evidence.py -v
```
