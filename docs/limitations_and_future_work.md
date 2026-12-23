# Limitations and Future Work (`limitations_and_future_work.md`)

## 1. Current Hardware & Algorithmic Limitations

### 1.1 Spatial Resolution Ceiling (1,073 Superpixels vs. ~350,000 Dense Pixels)
Scaling our hierarchical quantum formulation **4.86×** beyond v1 (from `221` to `1,073` fine edge-aligned superpixels) slashed real `ibm_kingston` error by **−38.5%** on `Motorcycle` (`3.076 → 1.892 px`) and narrowed the gap to dense CUDA SGM down to just `0.09–0.10 px` on `Piano` and `Adirondack`. Nevertheless, each fine superpixel still spans ~325 pixels (`~18×18 px`), compared to `350,000` independent pixel variables in Native CUDA SGM. Very fine high-frequency structures (thin wheel spokes, mirror stems, narrow furniture edges) therefore retain sharper pixel accuracy under dense GPU dynamic programming.

### 1.2 Wide Left-Border Occlusion Propagation (`Playtable` Stress Test)
Our 4-scene real-QPU campaign exposed a concrete algorithmic boundary condition on `Playtable`: while non-occluded `ibm_kingston` accuracy is solid (`1.89 px` MAE, and boundary MAE `3.15 px` beats CPU `StereoSGBM` `3.89 px`), pixels inside wide left-border unseen strips (`x < d_max` created by the close foreground table) incur **`18.79 px` Left-Occ MAE** (vs. `1.30 px` for CUDA SGM). Because local `5×5` tile Fusion-Moves propagate disparity across ~1–2 superpixels per round, wide occluded bands spanning 4+ contiguous superpixels cannot propagate background depth all the way from the right edge in 2 rounds without an explicit directional occlusion-inpainting move candidate.

### 1.3 NISQ Decoherence & Shot Dilution Above ~36 Qubits
Our Phase 3A scaling study on `FakeKingston` (156-qubit IBM Heron R2) empirically mapped the heavy-hex NISQ fidelity frontier for 2D planar degree-4 stereo lattices:
- `5×5` (`25q`, $p=1$, ISA 2Q depth `32.7`, `150` CZ): **88.2%** noisy gain retention *(live `ibm_kingston` achieved `< 0.4%` energy gap across 552 circuits with mean 2Q depth `12.1–16.2`!)*.
- `6×6` (`36q`, $p=1$, ISA 2Q depth `44.0`, `230` CZ): **100.0%** noisy gain retention on low-frustration tiles.
- `7×7` (`49q`, $p=1$, ISA 2Q depth `52.7`, `335` CZ): drops to **52.9%**.
- `7×8` (`56q`, $p=1$, ISA 2Q depth `43.0`, `395` CZ): drops to **21.0%** (severe decoherence).
- Depth-$p=2$ QAOA with heuristic linear-ramp angles doubles CZ depth (`80.0`) and **degrades** objective energy (`−192.0%`) under Heron noise without expensive per-tile 4D parameter optimization.

### 1.4 Cloud Latency & Runtime Gap vs. Local GPU
On an RTX 3060 Laptop GPU, warm Native CUDA AD-Census + 8-direction SGM runs end-to-end in **`0.090–0.094 s`** (`340–348 MB` VRAM). Executing 12 batched `SamplerV2` jobs (`138` circuits, `141,312` shots) on remote cloud `ibm_kingston` requires **`70.0 s` billed QPU** (`92–163 s` active window, `15.8–17.2 s` queue wait, **`170–233 s` total wall time**)—a **~1,800×–2,500×** wall-time gap that precludes real-time vision on cloud QPUs today.

### 1.5 Two-View Passive Stereo Occlusion Limits
Two-view passive stereo cannot observe surfaces hidden behind foreground objects (e.g., behind motorcycle wheels or behind chair slats). Our discontinuity-aware organized meshing (`5.5 cm` orthogonal / `8.0 cm` diagonal edge-length cutoff, `0` bridging triangles `> 10 cm`) intentionally leaves unseen regions open rather than hallucinating fabricated geometry, preserving geometric honesty (`4.4–6.7 mm` median 3D error) at the expense of watertight mesh completeness.

---

## 2. Scientific Roadmap & Future Work

1. **Multi-Tile Spatial Multiplexing on 156+ Qubit QPUs:** Pack 3–4 physically disjoint `5×5` (`25q`) tiles simultaneously onto separate high-fidelity islands of a 156-qubit Heron processor inside a single circuit execution—cutting billed QPU time and IBM RU consumption by **3×–4×** (`~0.30 RU` per 1,073-region scene!).
2. **Directional Background-Fill Proposal for Left-Occlusion Fusion Moves:** Adding an explicit right-to-left lowest-valid-background disparity candidate inside Fine Round 2 will directly resolve wide left-border occlusions (like `Playtable`) within a single Fusion-Move round without breaking the strictly local QUBO structure.
3. **Confidence-Targeted Quantum Refinement on Non-Submodular Ambiguities:** Instead of covering confident high-texture regions where local CUDA already succeeds, allocate dense `4×4` pixel-patch QUBOs exclusively to **ambiguous, non-submodular, low-confidence stereo regions** (specular highlights, reflections, textureless walls, occlusion borders) where classical graph-cuts and SGM struggle most.
4. **Error Mitigation & Live-Calibration Layout Selection:** Pair XY4 dynamical decoupling and measurement mitigation (TREX/M3) with daily `ibm_kingston` CZ-error-weighted layout routing to push high-fidelity tiles to 36–49 qubits.
5. **Co-Located QPU–GPU Data-Center Architectures & Fault-Tolerant Multi-Label QAOA:** Tightly coupled GPU–QPU interconnects will eliminate the ~100–160 s cloud latency overhead, while future logical qubits will enable deeper $p \ge 3$ QAOA and native constraint-preserving XY-mixers for direct multi-label stereo optimization.
