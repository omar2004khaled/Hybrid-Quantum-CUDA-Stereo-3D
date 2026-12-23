# Dataset Research, Screening & Scene Selection

## 1. Candidate Dataset Sources & Licensing

We investigated two widely established calibrated stereo benchmarks with subpixel or laser-scanned metric ground truth:

1. **Middlebury Stereo Evaluation 2014** (`https://vision.middlebury.edu/stereo/data/scenes2014/`)
   - *Citation:* D. Scharstein, H. Hirschmüller, Y. Kitajima, G. Krathwohl, N. Nešić, X. Wang, and P. Westling, *"High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth,"* GCPR 2014.
   - *Capture & GT:* High-resolution DSLR stereo pairs (~2800×1950 full RGB) with structured-light ground-truth disparity (`disp0.pfm`) and full metric calibration (`calib.txt`: `cam0`, `cam1`, `doffs`, `baseline` in mm, `ndisp`).
   - *License:* Freely available for academic research and publication with attribution.
2. **ETH3D Low-Resolution Two-View Stereo** (`https://www.eth3d.net/datasets`)
   - *Citation:* T. Schöps, J. L. Schönberger, S. Galliani, T. Sattler, K. Schindler, M. Pollefeys, and A. Geiger, *"A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos,"* CVPR 2017.
   - *Capture & GT:* Real indoor/outdoor scenes (~707–942 px monochrome grayscale) with high-precision laser-scanner GT (`disp0GT.pfm`).
   - *License:* CC BY-NC-SA 4.0.

---

## 2. Quantitative & Visual 3D Screening of All 14 Candidates

We downloaded, calibrated, and screened **10 Middlebury 2014 scenes** (with full CPU `StereoSGBM`, Native CUDA AD-Census SGM, and initial 3D point-cloud preview renders) plus **4 ETH3D scenes**:

- Visual screening sheets with initial CUDA 3D previews:
  - [`outputs/v2_datasets/screening_page1.png`](../outputs/v2_datasets/screening_page1.png) (`Motorcycle`, `Adirondack`, `Vintage`, `Piano`, `Backpack`)
  - [`outputs/v2_datasets/screening_page2.png`](../outputs/v2_datasets/screening_page2.png) (`Playroom`, `Jadeplant`, `Pipes`, `Recycle`, `Playtable`)
  - ETH3D contact sheet: [`outputs/dataset_selection/candidates_contact_sheet.png`](../outputs/dataset_selection/candidates_contact_sheet.png)
- Raw screening telemetry: [`outputs/v2_datasets/expanded_candidates_screening.json`](../outputs/v2_datasets/expanded_candidates_screening.json)

| Scene | Dataset | Native Res | Work Res (`D`) | GT Valid % | Depth Span (Ratio) | Boundary % | CPU MAE | CUDA MAE | CUDA Bad-2px | CUDA Depth MAE | Selected? |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **Motorcycle** | Middlebury 2014 | 2964×2000 RGB | `720×486 (80)` | 97.2% | 2.22–4.65 m (2.10×) | 7.06% | 1.94 px | **1.14 px** | **6.5%** | 0.069 m | **YES (Baseline)** |
| **Playtable** | Middlebury 2014 | 2724×1848 RGB | `720×488 (80)` | 96.9% | 1.49–2.88 m (1.93×) | 5.15% | 1.49 px | **0.90 px** | **8.5%** | **0.035 m** | **YES** |
| **Piano** | Middlebury 2014 | 2820×1920 RGB | `720×490 (80)` | 94.2% | 1.78–2.75 m (1.55×) | 4.81% | 1.91 px | **1.47 px** | 20.1% | 0.065 m | **YES** |
| **Adirondack** | Middlebury 2014 | 2880×1988 RGB | `720×497 (80)` | **99.4%** | 1.89–2.98 m (1.58×) | 2.87% | 2.64 px | **1.51 px** | **7.9%** | **0.043 m** | **YES** |
| Recycle | Middlebury 2014 | 2864×1924 RGB | `720×484 (80)` | 98.0% | 1.50–2.42 m (1.62×) | 3.25% | 1.00 px | 0.68 px | 5.6% | 0.020 m | Screened out (single simple bin) |
| Backpack | Middlebury 2014 | 2940×2016 RGB | `720×494 (64)` | 97.6% | 2.30–3.22 m (1.40×) | 9.16% | 1.66 px | 1.10 px | 10.1% | 0.025 m | Screened out (shallow depth, repeating mesh) |
| Vintage | Middlebury 2014 | 2912×1924 RGB | `720×476 (192)` | 97.0% | 1.35–3.46 m (2.56×) | 3.88% | 5.85 px | 1.94 px | 19.2% | 0.058 m | Screened out (large textureless blank wall) |
| Pipes | Middlebury 2014 | 2960×1924 RGB | `720×468 (80)` | 95.8% | 3.08–7.36 m (2.39×) | 7.40% | 3.10 px | 2.21 px | 15.4% | 0.248 m | Screened out (cluttered dark pipe shadows) |
| Playroom | Middlebury 2014 | 2800×1908 RGB | `720×491 (96)` | 93.9% | 2.58–4.16 m (1.61×) | 6.80% | 3.33 px | 3.45 px | 26.0% | 0.115 m | Screened out (dark interior matching noise) |
| Jadeplant | Middlebury 2014 | 2632×1988 RGB | `720×544 (176)` | 97.6% | 2.04–3.20 m (1.57×) | 8.33% | 18.26 px | 8.75 px | 23.6% | 0.082 m | Screened out (severe shadow failures) |
| ETH3D (`facade_1s`, `playground_1l`, `delivery_area_1l`, `terrains_1l`) | ETH3D | 707–942 Gray | Native | 49.6–88.3% | 9–15 px Δd | — | — | — | — | — | Screened out (grayscale, tiny Δd, sparse GT) |

---

## 3. Rationale for the Final 4-Scene Suite (`configs/datasets_v2.yaml`)

1. **`Motorcycle` (Baseline Vehicle & Mechanical Workshop):** Preserves exact continuity with the v1 baseline so every v2 formulation improvement is measured apples-to-apples against v1 (`3.076 px` → v2). Rich complex geometry (spokes, engine, handlebars, bench, shelves) and `2.10×` depth variation.
2. **`Playtable` (Multi-Object Indoor Furniture & Toys):** Visual inspection of `screening_page2.png` revealed an exceptionally clean, colorful, immediately recognizable 3D scene—a white children's table topped with colorful blocks, two wooden chairs at staggered depths, an orange bucket, woven basket, and toy shelves—achieving `0.90 px` CUDA MAE (`3.5 cm` depth MAE) and `96.9%` GT coverage.
3. **`Piano` (Warm Indoor Living Room & Musical Instruments):** Visual inspection of `screening_page1.png` showed the densest, most cohesive indoor 3D preview—upright wooden piano, open sheet music, bench, acoustic guitar, glowing red lamp, and side table—combining crisp piano/guitar contours with smooth wooden panels (`1.47 px` CUDA MAE).
4. **`Adirondack` (Iconic Slatted Chair, Fabric & Wall Map):** Highest GT completeness across all candidates (**99.4%**), tightest epipolar alignment (**0.14 px**), and iconic slatted chair + yellow mug + red blanket + stacked books geometry with challenging low-texture wood/wall areas that meaningfully test MRF spatial regularization.

**Rectification Validation:** `Motorcycle-imperfect` is retained to verify Hartley uncalibrated stereo rectification under controlled geometric perturbation (`5.988 px → 0.284 px`, **21.1×** epipolar residual reduction).
