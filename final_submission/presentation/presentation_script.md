# Presentation Speaker Script — Hybrid Quantum–CUDA Stereo 3D Reconstruction

**Author:** Omar Khaled Hussein (Student ID: 22010962)  
**Institution:** Alexandria University, Faculty of Engineering, Department of Computer and Systems Engineering  
**Slide Deck:** [`final_presentation.pptx`](final_presentation.pptx) (20 slides, 16:9 widescreen, embedded speaker notes synchronized verbatim below)

---

## Slide 01 — Title & Author Information

Welcome everyone. My name is Omar Khaled Hussein, Student ID 22010962, from the Department of Computer and Systems Engineering, Faculty of Engineering, Alexandria University. Today I am presenting my research project: Hybrid Quantum–CUDA Stereo 3D Reconstruction. This project investigates whether a real gate-based superconducting quantum processor—specifically IBM's 156-qubit Heron processor ibm_kingston—can work together with native NVIDIA CUDA GPU kernels to solve dense two-view stereo matching and produce calibrated, recognizable 3D reconstructions like the two real-QPU models shown on the right. Every number we present today has been independently audited against live IBM Quantum job logs and raw Middlebury 2014 ground truth.

---

## Slide 02 — Research Motivation

Why combine GPUs and quantum processors for stereo 3D reconstruction? Dense stereo vision has two very different computational bottlenecks. First, evaluating matching costs across 28 million pixel-disparity pairs is embarrassingly parallel—something an NVIDIA CUDA GPU crushes in milliseconds. Second, enforcing global 3D smoothness without blurring sharp object edges is an NP-hard Markov Random Field combinatorial problem. Today's 156-qubit quantum processors cannot store megapixel images, so putting the entire pipeline on a QPU is impossible. Instead, we let CUDA do what GPUs do best, and ask whether real gate-based QAOA on IBM hardware can genuinely solve the hard combinatorial optimization core. Crucially, our posture is strictly scientific: we test honestly rather than assuming quantum advantage.

---

## Slide 03 — Problem Definition

Here is our precise problem formulation. We define one common stereo energy functional balancing the photometric matching cost C against an edge-aware, truncated Huber smoothness penalty. The edge weight w_pq prevents smoothing across color boundaries, while the truncated cap lets foreground objects detach cleanly from distant walls. To keep the study scientifically honest, we enforce four strict rules: full-scene hardware participation with no hidden simulator substitution, both end-to-end and controlled same-QUBO comparisons, crystal-clear distinction between superpixel variables and raw image pixels, and bit-for-bit verification of every IBM job and ground-truth metric.

---

## Slide 04 — Stereo Vision Fundamentals

For colleagues outside computer vision, here is the geometry in thirty seconds. Because the left and right cameras are horizontally rectified—verified to better than 0.14 pixels vertically on all four scenes—any 3D point appears on the same row in both images, shifted horizontally by disparity d. From disparity, focal length f_x, and baseline B, triangulation immediately gives metric 3D coordinates X, Y, Z. To match pixels robustly under real lighting variations, we use Mei's AD-Census cost combining color difference, a 62-bit local intensity ordering transform called Census, and horizontal gradient. Notice also that depth error grows quadratically with distance, and pixels on the far-left edge where x is smaller than the true disparity are physically invisible to the right camera—an important detail we will revisit later.

---

## Slide 05 — Proposed Hybrid Architecture

This diagram shows our complete three-tier heterogeneous architecture. On top, the Intel Core i7 CPU handles calibrated input, two-scale edge-aligned SLIC superpixels, analytical p=1 QAOA angle calculation, and Open3D surface meshing. In the middle, our RTX 3060 GPU runs native CUDA kernels to compute the heavy dual-view AD-Census cost volumes in 21 milliseconds. Crucially, notice that Baseline B—our classical CUDA 8-direction SGM—is completely isolated and NEVER feeds into the hybrid quantum branch. At the bottom, the real 156-qubit IBM processor ibm_kingston receives purely local CUDA costs packaged as 25-qubit Fusion-Move QUBOs, performs 100% of the global MRF discrete inference across 138 overlapping tiles per scene, and returns measured bitstrings for identical surface recovery.

---

## Slide 06 — Classical CUDA Stereo Pipeline

To ensure genuine GPU acceleration rather than CPU wrappers labeled as CUDA, we wrote 1,065 lines of native CUDA C++ targeting Compute Capability 8.6 on our RTX 3060 Laptop GPU. All nine kernel groups are summarized on the left. Two design points matter most: first, the 9×7 Census transform packs 62 bits into a single 64-bit register so Hamming distance executes in one hardware popcount instruction; second, the 8-direction SGM dynamic programming kernel runs exclusively in the classical CUDA baseline and is strictly off-limits to the hybrid quantum pipeline. Independent verification confirmed 10⁻⁷ numerical parity against a pure CPU reference, less than 350 megabytes of VRAM usage, and 87% peak live SM utilization via NVML.

---

## Slide 07 — Quantum Optimization Formulation

How do we map stereo matching onto a noisy superconducting quantum processor without wasting qubits? Earlier quantum-stereo papers used one-hot encoding, assigning one qubit per disparity label plus heavy penalty terms. On a tiny 2×2 patch with just 3 labels, we verified that one-hot encoding needs 86 two-qubit gates and loses 82.7% of shots to invalid constraint violations under Heron noise! Instead, we adopt Lempitsky's Binary Fusion Move: each superpixel uses just one qubit x_r choosing between two complete candidate disparity maps. Every bitstring is 100% feasible with zero penalty terms, exterior neighbors inject exact boundary magnetic fields, and 70% to 78% of stereo tile edges are genuinely non-submodular. Exact spin substitution maps each 5×5 tile to a 25-qubit Ising Hamiltonian verified to machine precision (10⁻¹⁵).

---

## Slide 08 — QAOA Circuit & IBM Hardware

Because superconducting hardware uses a sparse heavy-hex lattice rather than a degree-4 2D grid, transpilation adds SWAP gates that accumulate noise quickly. Before spending any real IBM quota, we ran the scaling study shown on the right using FakeKingston ISA transpilation and calibrated noise. At 25 and 36 qubits with depth p=1, QAOA retains 88% to 100% of the energy gain; beyond 36 qubits, noisy retention drops to 53% at 49 qubits and 21% at 56 qubits, and heuristic p=2 at 36 qubits fails completely at 2Q depth 80. Selecting 5×5 25-qubit tiles with Ozaeta's closed-form analytical p=1 angles and XY4 dynamical decoupling produced compact real circuits averaging 12 to 16 two-qubit depth across 58 live verified DONE jobs on ibm_kingston, matching live IBM Cloud counts bit-for-bit across all 578 circuits.

---

## Slide 09 — Coarse-to-Fine Superpixel Optimization

Our initial v1 baseline achieved 3.076 pixels MAE on Motorcycle on live ibm_kingston—significantly worse than dense CUDA's 1.136 pixels. Crucially, our forensic audit discovered that real QPU matched Classical Simulated Annealing within 0.006 pixels on that 221-region graph! That proved the bottleneck was coarse superpixel resolution, not quantum failure. By upgrading to our v2 hierarchical formulation—13×17 coarse superpixels feeding 29×37 fine superpixels (4.86 times more spatial variables), plus dual-view LRC confidence and Truncated Huber smoothness—we slashed live ibm_kingston error on Motorcycle by 38.5% down to 1.892 pixels, beating OpenCV CPU StereoSGBM while packing all 138 circuits into just 12 batched SamplerV2 jobs.

---

## Slide 10 — Experimental Setup & Datasets

After screening 14 real stereo datasets across Middlebury 2014 and ETH3D, we selected four visually distinct, calibrated Middlebury 2014 scenes: Motorcycle for sharp mechanical geometry, Piano for indoor textureless walls and musical instruments, Adirondack for fine chair slats and 99.4% ground-truth density, and Playtable for complex tabletop toys with extreme close-range left-edge disparities. All six methods run on identical 720-pixel rectified inputs with disparity range 80. Every accuracy metric was independently recalculated from raw Middlebury PFM ground truth to zero discrepancy, and statistical comparisons use paired Wilcoxon tests over over 1,300 non-overlapping 16×16 spatial blocks per scene to prevent pixel-autocorrelation bias.

---

## Slide 11 — CUDA Performance Results

Here are our synchronized multi-repetition CUDA benchmarks on the RTX 3060. On the left, comparing the exact same AD-Census cost volume algorithm on CPU versus GPU yields an honest 86× to 99× end-to-end wall speedup including PCIe transfers and allocation, and 330× to 376× pure GPU kernel speedup. On the right, our full CUDA 8-direction SGM runs in 77.4 to 77.9 milliseconds median wall time—a 6.3× to 6.7× median speedup over CPU StereoSGBM—while slashing disparity error by 23% to 43%. In the spirit of full transparency, our audit also highlighted that 95% of CPU StereoSGBM's 500 millisecond runtime comes from its Python occlusion-fill loop while OpenCV's compiled C++ core runs in about 21 milliseconds.

---

## Slide 12 — Disparity Accuracy Comparison

Here is our authoritative four-scene disparity MAE table—where lower values are better—recalculated independently to six decimal places. Native CUDA AD-Census SGM clearly wins every scene at 0.90 to 1.51 pixels MAE because it optimizes all 350,000 pixels directly. Remarkably, our live ibm_kingston quantum pipeline outperforms OpenCV CPU StereoSGBM on three of four scenes—cutting Adirondack error by 38.9% and Piano error by 18.1%, and even achieving the lowest metric depth MAE on Piano at 6.47 centimeters. Notice however that Playtable is a clear outlier at 2.62 pixels for both Real QPU and Classical SA, which we diagnosed down to the exact pixel strip and will explain shortly.

---

## Slide 13 — Statistical Significance & Ablation

This slide answers the two most important scientific questions a reviewer will ask. First: did the real QPU actually contribute, or did classical post-refinement do all the work? Our controlled A-through-G ablation on the left—with exact 0.0-pixel bit-for-bit replay of archived ibm_kingston counts—proves the QPU genuinely reduces error by 0.27 to 1.06 pixels beyond identical classical initialization and identical refinement. On Piano and Adirondack, the QPU accounts for more than three times as much accuracy gain as all post-refinement combined. Second: did the QPU beat Classical Simulated Annealing? No! Although single-run QPU numbers were 0.01 to 0.02 pixels lower on paper, paired Wilcoxon tests across over 1,300 spatial blocks yield p-values from 0.17 to 0.98 with a 0.000 median difference. Real QPU achieves statistical parity with SA—proving physical fidelity, not quantum superiority.

---

## Slide 14 — 3D Reconstruction Results

Moving from 2D disparity maps to 3D geometry: every method passes through identical calibrated GPU back-projection, gradient flying-pixel filtering, Open3D statistical outlier removal, and discontinuity-gated triangulation with a 5.5-centimeter orthogonal edge threshold so foreground objects never web onto background walls. Across all 16 audited meshes, there are zero bridging triangles above 10 centimeters and zero degenerate triangles. Quantitatively against ground-truth 3D clouds, CUDA SGM ranks first on every scene, while live ibm_kingston QPU ranks second overall—achieving 4.4 to 6.7 millimeter median accuracy and outperforming CPU StereoSGBM on Chamfer distance and F-score on Motorcycle, Piano, and Adirondack. The clay-shaded Adirondack normal render below shows crisp chair slats and book edges without relying on RGB colors to hide defects.

---

## Slide 15 — Four-Scene Visual 3D Comparison

Here are all four live ibm_kingston 3D reconstructions shown from four viewing angles each. Top left, Motorcycle cleanly resolves the red tank, chrome engine pipes, front fork, wheels, and workshop shelves with 95.5% F-score at 50 millimeters. Top right, Adirondack is our strongest relative QPU result at 96.4% F-score and 4.4 millimeter median accuracy—notice every wooden chair slat, the yellow mug, books, and wall map. Bottom left, Piano captures the upright keys, sheet music, bench, guitar, and glowing lamp. Bottom right, Playtable produces sharp foreground toys and chairs at 5.0 millimeter median accuracy, while transparently displaying the far-left unseen border defect we now diagnose on Slide 16.

---

## Slide 16 — Quantum Contribution & Limitations

Why did Playtable score 2.62 pixels on QPU and 2.64 on SA—even losing to Random-1024? Looking at the error map on top, 4.3% of pixels along the far-left unseen strip cause over 30% of the entire scene's error, whereas the interior scores a clean 1.55 pixels. Because close furniture produces 70-pixel disparities at x=0, neutralizing out-of-bounds costs left an artificial low-disparity minimum in the energy that strong solvers—both SA and QPU—faithfully minimized. Testing a 12-line directional right-to-left background proposal locally at zero IBM cost cut left-occluded error by 82.4% and dropped Ideal QAOA to 1.56 pixels. On the right, we also summarize our broader NISQ limitations transparently: the superpixel resolution ceiling, the 36-qubit p=1 heavy-hex depth frontier, and two minor code-audit findings.

---

## Slide 17 — Runtime & Resource Comparison

A fair performance comparison must never pit warm GPU kernel milliseconds against a full cloud quantum workflow without breaking down every stage. On the left, our log-scale 12-stage breakdown shows that median CUDA SGM finishes in 78 milliseconds, Classical SA in 14 seconds, and live ibm_kingston in 170 to 233 seconds across the four scenes—comprising 70 seconds of billed QPU sampling, 16 seconds of queue waiting, 3 to 11 seconds of transpilation, and about 100 seconds of cloud API and active-window overhead. Even ignoring cloud delays, 70 seconds of superconducting sampling is roughly 900 times slower than local CUDA. On the right, our complete 58-job campaign consumed exactly 4.638904 RUs out of our 10-RU monthly Open Plan allowance—matching IBM's billing API to six decimal places and preserving 53.61% of our free quota.

---

## Slide 18 — Conclusion & Future Work

To conclude, our study proves four verified findings: first, full-scene gate-based QAOA on real 156-qubit IBM hardware is practical today with zero-penalty Fusion Moves; second, live QPU decisions genuinely drive large disparity and 3D mesh gains—beating OpenCV CPU StereoSGBM on three of four scenes; third, native CUDA dominates practical accuracy and real-time speed; and fourth, there is no quantum advantage over Classical Simulated Annealing on current NISQ hardware. Looking ahead, the clearest engineering wins are spatially multiplexing four to five 25-qubit tiles simultaneously onto one 156-qubit Heron chip to cut QPU cost by 4× to 5×, focusing qubits selectively on low-confidence occlusion regions, incorporating our directional occlusion fix, and testing higher-connectivity processors with co-located GPU–QPU runtimes.

---

## Slide 19 — Selected References

Here are twelve core verified references underpinning this research, spanning Middlebury 2014, AD-Census, Semi-Global Matching, Fusion Moves, SLIC superpixels, QAOA, Ozaeta's closed-form single-layer expectation formula, prior quantum stereo and optical-flow papers, Qiskit, and Open3D. The full 21-reference bibliography with DOIs is provided in the accompanying LaTeX research report.

---

## Slide 20 — Questions & Discussion

Thank you very much for listening. Everything presented today—including the compiled LaTeX research report, 58 verified live ibm_kingston job logs, native CUDA kernels, interactive Open3D point clouds and meshes, and our complete offline verification test suite—is organized and reproducible in the project repository. I would be happy to answer any questions about the quantum QUBO formulation, IBM Heron hardware behavior, CUDA optimization, or 3D reconstruction results.

---
