# Phase 5A — IBM Quantum Hardware Feasibility, Transpilation & Credential Status
 
## 1. Local Credential & Authentication Check

- Checked local Qiskit Runtime store (`~/.qiskit/qiskit-ibm.json`) — no pre-existing IBM Quantum credentials were configured.
- Tested authentication against both `channel="ibm_quantum_platform"` and `channel="ibm_cloud"` (without persisting or logging any secret in this repository).
- **Finding (Honest Block):** The string provided in chat starts with `ApiKey-<uuid>`, which is an **IBM Cloud IAM API Key ID** (public key identifier), **not** the secret API key value itself. IBM Cloud returned:
  `InvalidAccountError: 'Unable to retrieve instances. Please check that you are using a valid API token.'`
- Cleared the invalid temporary local config (`QiskitRuntimeService.delete_account()`).
- Provided a secure local setup script (`scripts/00_configure_ibm_local.py`) that saves the real secret IBM Quantum Platform API key strictly to `~/.qiskit/qiskit-ibm.json` (outside the repository) via hidden prompt or transient environment variable, with zero key storage in code, logs, or reports.

## 2. Offline IBM Heron R2 Transpilation & Resource Estimation

Using Qiskit IBM Runtime's exact 156-qubit Heron R2 calibration profiles (`FakeFez` and `FakeKingston`, matching the coupling maps and native gate sets `cz, rz, sx, x` of real `ibm_fez` and `ibm_kingston`), we transpiled all **12 overlapping 25-qubit stereo Fusion-Move QAOA circuits** covering **100% of all 221 superpixels** of `Motorcycle` (`optimization_level=3`, `outputs/ibm_qpu_logs/offline_heron_isa_estimate.json`):

| Heron Backend Profile | Logical Qubits / Tile | Circuits / Full-Image Round | Shots / Circuit | Mean ISA Depth | Mean ISA 2Q (CZ) Depth | Max ISA 2Q Depth | Mean CZ Gates | Est. QPU Time (1 Round, 12 tiles) | Est. QPU Time (2 Rounds, 24 tiles) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fake_fez` (156q Heron R2) | 25 | 12 (4 color batches) | 1,024 | **83.4** | **27.8** | 42 | **122.1** | **5.2 – 12.7 s** | **10.4 – 25.4 s** |
| `fake_kingston` (156q Heron R2) | 25 | 12 (4 color batches) | 1,024 | **83.7** | **27.8** | 42 | **122.1** | **5.2 – 12.7 s** | **10.4 – 25.4 s** |

> **Strict Labeling Note:** The table above reflects **offline ISA transpilation onto IBM Heron R2 device models (`FakeFez` / `FakeKingston`)**—not real QPU execution. Real QPU telemetry will be archived under `outputs/ibm_qpu_logs/jobs/` once live authentication is configured and workload approval is granted.

## 3. Proposed Real-QPU Execution Plan (Pending Valid API Key & User Approval)

1. **Step 1 — Account & Quota Verification + Tiny 9-Qubit Hardware Probe** (`scripts/05_ibm_check_and_estimate.py --run-probe`):
   - Verifies live `ibm_fez` / `ibm_kingston` availability, queue depth, and remaining Open Plan monthly seconds (`service.usage()`).
   - Executes **1 tiny 9-qubit stereo tile** (512 shots, **~0.5–1.5 s QPU time**) and compares exact vs ideal sim vs noisy sim vs real QPU.
2. **Step 2 — 100% Full-Image Real-QPU Stereo Execution** (`scripts/06_run_ibm_qpu.py`):
   - **Option A (All 3 Scenes, 2 Fusion Rounds, 100% full-image coverage)**: 72 circuits (24 batched `SamplerV2` jobs, 1,024 shots each) -> estimated **~31–76 seconds** total QPU time (~5%–13% of IBM Open Plan's 600 s monthly allowance).
   - **Option B (Conservative — Primary Scene `Motorcycle` first, 2 Rounds, 100% full-image coverage)**: 24 circuits (8 batched `SamplerV2` jobs, 1,024 shots each) -> estimated **~10–25 seconds** total QPU time (~2%–4% of monthly allowance), then expand to `Vintage` and `Adirondack` after inspecting exact QPU usage.
