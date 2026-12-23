# Verified Real IBM Quantum Execution Report (`verified_quantum_execution.md`)

**Audit Date:** 2026-12-23 | **Audit Method:** Strictly read-only live queries to IBM Quantum Platform (`QiskitRuntimeService().backend`, `.job`, `.result()`, `.inputs`, `.metrics()`, `.usage()`). **Zero new IBM Quantum jobs were submitted during this audit.**  
**Machine-Readable Evidence:** [`final_audit/data/phase1_quantum_audit.json`](data/phase1_quantum_audit.json)

---

## 1. Live Backend Identity & Real-QPU Verification

| Property | Live Verified Value from IBM Quantum API | Status |
|---|---|---|
| **Backend Name** | `ibm_kingston` | Real QPU |
| **Is Simulator (`configuration().simulator`)** | `False` (`is_real_qpu = True`) | **VERIFIED REAL QPU** |
| **Processor Family & Revision** | `Heron` rev `2` (`backend_version = 1.0.0`) | Verified |
| **Physical Qubits / Heavy-Hex Edges** | `156` physical qubits / `352` coupling edges | Verified |
| **Native ISA Gate Set** | `cz, delay, id, if_else, measure, reset, rz, sx, x, xslow` | Verified |
| **IBM Runtime Instance & Plan** | `open-instance` (IBM Open Plan, free limit `600 s` / `10.0 RUs`) | Verified |

---

## 2. Independent Live Verification of All 58 Archived Jobs (`v1` + `v2`)

Every archived job JSON across both `outputs/ibm_qpu_logs/` (preserved v1 baseline) and `outputs/v2_ibm_qpu/` (upgraded v2 4-scene suite) was fetched live from IBM Quantum Cloud and cross-checked **bit-for-bit** against local archived measurement dictionaries (`all_counts`):

| Audit Check | Result | Verdict |
|---|---|---|
| **Total Archived Hardware Jobs Checked** | **58** (`1` v1 probe + `8` v1 Motorcycle + `1` v2 probe + `48` v2 4-scene) | **VERIFIED** |
| **Unique Job IDs / Duplicate Jobs** | `58` unique / **`0` duplicates** | **VERIFIED** |
| **Live Job Status `DONE`** | **`58 / 58` DONE** (`0` failed, `0` cancelled, `0` incomplete) | **VERIFIED** |
| **Simulator Jobs Masquerading as Hardware** | **`0` simulator jobs** (all 58 executed on real `ibm_kingston`) | **VERIFIED** |
| **Unverified / Missing API Records** | **`0` unverified** | **VERIFIED** |
| **PUB Bit-for-Bit Measurement Parity (`live_counts == local_counts`)** | **`578 / 578` PUBs (100.00% exact match)** | **VERIFIED** |
| **Total Verified Real QPU Shots** | **`591,360` shots** (`25,088` v1 + `1,024` v2 probe + `565,248` v2 scenes) | **VERIFIED** |
| **Local vs. Live IBM RU Discrepancies** | **`0` mismatches** (`|local - live| < 1e-6` on all 58 jobs) | **VERIFIED** |
| **Exact Account RU Ledger Sum Check** | Sum of 58 live jobs = **`4.638904 RUs` (`314.0 s`)** == `service.usage()` **`4.638904 RUs` (`314 s`)** | **EXACT MATCH (6 decimals)** |
| **Remaining Free Monthly Quota** | **`5.361096 RUs` (`286 s`, 53.61% untouched, `usage_limit_reached = False`)** | **VERIFIED** |

---

## 3. Live Physical Qubit Layout & Dynamical Decoupling Verification (`job.inputs["quantum_program"]`)

Querying IBM Quantum's live `job.inputs["quantum_program"].items` directly recovered the actual scheduled 156-qubit `QuantumCircuit` objects executed on `ibm_kingston` (confirming physical qubit layouts, CZ gate counts, 2Q depths, and XY4 dynamical decoupling `delay` gates):

| Sample Audited Job | Campaign | Circuits | Live Physical Qubit Count | Example Active Physical Qubits on `ibm_kingston` (156q) | Live 2Q Depth | Live CZ Gates | XY4 DD `delay` Gates |
|---|---|---:|---:|---|---:|---:|---:|
| `dclglh4f4m3s73chm82g` | v1 9q Probe | 1 | 9 | `[44, 45, 46, 47, 57, 66, 67, 68, 69]` | 17 | 43 | 983 |
| `dclglqcs3rfc73bdndi0` | v1 Motorcycle R1 B0 | 4 | 25 | PUB0: `[50, 51, 57, 58, 64..74, 78, 79, 87..94]` | 34 | 162 | 1,278 |
| `dclhace3bgfs73drsdi0` | v2 25q Fine Probe | 1 | 25 | `[38, 44..51, 57, 58, 67..73, 78, 79, 89..93]` | 48 | 177 | 1,303 |
| All 20 inspected batch-0 & probe jobs | v1 + v2 (`Motorcycle`, `Piano`, `Playtable`, `Adirondack`) | 100% checked | 9 or 25 | Connected heavy-hex patches on 156-qubit `ibm_kingston` | 4–48 | 8–177 | Active XY4 DD |

*Note:* Local job JSONs archived `isa_depth`, `isa_2q_depth`, `isa_2q_gates`, and `isa_ops`, but did not save the explicit `measured_physical_qubits` list locally; this audit independently recovered and archived those live physical layouts directly from IBM Quantum Cloud into `final_audit/data/phase1_quantum_audit.json`.

---

## 4. Per-Campaign Execution, Coverage & Resource Breakdown

| Campaign / Scene | Jobs (`DONE`) | Circuits (PUBs) | Verified Shots | Superpixel Graph Coverage | Mean ISA Depth / 2Q / CZ | Billed QPU Time | Active QPU Window | Queue Wait | Cloud Roundtrip Wall | Actual RUs |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| v1 9q Probe (`Motorcycle`) | 1 / 1 | 1 | 512 | `9` regions (`3×3` patch) | `54.0 / 17.0 / 43.0` | 3.0 s | 3.92 s | 1.12 s | 5.04 s | `0.037275` |
| v1 `Motorcycle` Baseline | 8 / 8 | 24 | 24,576 | `221/221` R1 & R2 (100%) | `66.1 / 20.1 / 79.7` | 28.0 s | 37.95 s | 10.64 s | 57.29 s | `0.388644` |
| v2 25q Fine Probe (`Motorcycle`) | 1 / 1 | 1 | 1,024 | `25` fine regions (`5×5` tile 31) | `142.0 / 48.0 / 177.0` | 3.0 s | 11.56 s | 1.20 s | 14.55 s | `0.039574` |
| **v2 `Motorcycle`** | **12 / 12** | **138** | **141,312** | Coarse `221/221`; Fine R1 & R2 `1,073/1,073` | `44.3 / 12.1 / 41.0` | **70.0 s** | 136.01 s | 15.81 s | 197.08 s | **`1.042911`** |
| **v2 `Piano`** | **12 / 12** | **138** | **141,312** | Coarse `221/221`; Fine R1 & R2 `1,073/1,073` | `51.9 / 14.8 / 51.4` | **70.0 s** | 163.45 s | 16.04 s | 215.25 s | **`1.043566`** |
| **v2 `Playtable`** | **12 / 12** | **138** | **141,312** | Coarse `221/221`; Fine R1 & R2 `1,073/1,073` | `55.4 / 16.2 / 57.6` | **70.0 s** | 100.77 s | 17.19 s | 155.96 s | **`1.043904`** |
| **v2 `Adirondack`** | **12 / 12** | **138** | **141,312** | Coarse `221/221`; Fine R1 & R2 `1,073/1,073` | `46.1 / 12.6 / 43.1` | **70.0 s** | 92.37 s | 17.09 s | 144.74 s | **`1.043030`** |
| **Grand Total** | **58 / 58** | **578** | **591,360** | **100% Superpixel Graph Coverage** | — | **314.0 s** | **546.03 s** | **79.09 s** | **789.91 s** | **`4.638904`** |

### Strict Coverage Disambiguation
- **Quantum Hardware Execution Coverage:** `100.0%` of submitted circuits (`552 / 552` v2 circuits, `24 / 24` v1 circuits, `2 / 2` probes) executed on real `ibm_kingston`.
- **Optimization Graph Coverage:** `100.0%` of hierarchical superpixel variables (`221 / 221` coarse + `1,073 / 1,073` fine across both Round 1 and Round 2) participated directly as logical qubits in completed `ibm_kingston` tiles.
- **Original Image Pixel Coverage:** `100.0%` of pixels belong to an optimized coarse & fine superpixel (~325 image pixels per fine superpixel), **NOT** 1-to-1 pixel-to-qubit mapping (~350,000 pixels cannot map to 156 qubits). Pixel-level subpixel detail is recovered post-QPU via same-surface slanted planes and `±4 px` CUDA narrow-band refinement applied identically across all hybrid solvers.

---

## 5. Mathematical Formulation, QUBO Fidelity & Shot-Distribution Audit

### 5.1 Code-vs-Math Equivalence Tests (`Motorcycle` Fine-Scale Real Patches)
| Test Patch | Qubits | Non-Submodular Edges | $\max |\Delta E_{\text{QUBO}} - \Delta E_{\text{MRF}}|$ | $\max |E_{\text{QUBO}} - E_{\text{Ising}}|$ | $|E_{p=1}^{\text{analytical}} - E_{p=1}^{\text{Statevector}}|$ | Exact Ground State | SA / Ideal / Noisy (1024) |
|---|---:|---:|---:|---:|---:|---:|---|
| `3×3` fine patch | 9 | 7 / 9 | `2.19e-05` *(float32 sum)* | `2.67e-15` | `4.44e-15` | `3.183066` | All hit `3.183066` (100% feasible) |
| `3×4` fine patch | 12 | 9 / 13 | `2.19e-05` *(float32 sum)* | `2.67e-15` | `1.07e-14` | `3.815325` | All hit `3.815325` (100% feasible) |

### 5.2 All-552 v2 Real QPU Circuit Sample Distribution & Equal-Shot Audit
- **Feasibility:** **`552 / 552` (100.0%)** PUBs achieved 100.0% feasible bitstrings (Binary Fusion-Move has zero penalty constraints).
- **Sample Quality vs. Exact Noiseless Expectation:** Across all 552 real 25-qubit `ibm_kingston` circuits, mean hardware energy exceeded the exact analytical noiseless $p=1$ expectation by only **`+0.0769 ± 0.0956`** energy units, while the best sampled bitstring beat or matched the noiseless analytical expectation on **`552 / 552` (100.0%)** circuits (mean best minus analytical = **`−0.4684`**). Mean unique bitstrings per 1,024 shots = `1,022.3` (high diversity over $2^{25}$ states).
- **Controlled 25-Qubit Fine Probe (`dclhace3bgfs73drsdi0`, Tile 31, 30 Non-Submodular Edges) Equal-Shot Check:**
  - `e_stay = 7.258553` | Uniform Random (1,024 shots): best **`9.188312`** (mean `12.0134`, fails to beat stay!)
  - Classical SA (`40×300`): `7.258553` | Ideal QAOA (`512` / `1,024`): `7.258553` (mean `8.410` / `8.403`)
  - Noisy QAOA (`256` / `1,024`): `7.258553` (mean `8.622` / `8.662`)
  - **Real `ibm_kingston` QPU (`1,024` shots):** **`7.258553`** (mean `8.9974`); subsampled to `512` / `256` shots (20 resamples): mean best `7.2657` / `7.2872` — confirming both real QPU competence AND quantifying the shot-count asymmetry discovered in Phase 3 (`1,024` QPU vs `512` Ideal vs `256` Noisy in v2 defaults).

### 5.3 Implementation Subtleties Uncovered by Code Inspection
1. **Overlap Update Semantics (`v2_hierarchical.py:522–529`):** Within a round's 4 color batches, `cand0` is fixed at the start of the round and tile updates execute `if best_x[li] == 1: curr_disp[gr] = cand1[gr]` (an OR-merge on overlapping boundary nodes rather than reverting `best_x[li] == 0` nodes to `cand0`). While applied identically across SA, Ideal, Noisy, and Real QPU, Phase 7 local testing showed true coordinate descent improves `Playtable` fine MRF energy by `1.87` units (`343.62 → 341.75`).
2. **Documentation Typo Caught & Fixed:** Earlier `docs/hardware_execution_report.md` Section 4.5 listed mistyped v1 job IDs (`dclglr63...`); the live audit verified the true v1 IDs (`dclglqcs3rfc73bdndi0 ... dclgm9sf4m3s73chm8ug`) directly against `outputs/ibm_qpu_logs/jobs/` and IBM Quantum Cloud and corrected Section 4.5.
