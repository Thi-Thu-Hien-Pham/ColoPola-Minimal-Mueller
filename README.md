# ColoPola-Minimal-Mueller

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)
[![Dataset: Zenodo](https://img.shields.io/badge/Dataset-10.5281%2Fzenodo.10068018-008080.svg)](https://doi.org/10.5281/zenodo.10068018)

Official source code for polarimetric preprocessing, physical admissibility auditing, multi-seed deep transfer learning, mechanistic ablations, and statistical evaluation accompanying the manuscript:

> **Optimal Minimal Mueller Matrix Element Combinations for High-Accuracy, Acquisition-Efficient Deep Learning in Colorectal Cancer Histopathology**
>
> Thai-Chau Nguyen<sup>1</sup>, Thanh-Hai Le<sup>2</sup>, Ngoc-Bich Le<sup>1,\*</sup>, Thi-Thu-Hien Pham<sup>1,\*</sup>
>
> <sup>1</sup>Faculty of Electronics Technology, Industrial University of Ho Chi Minh City, Ho Chi Minh City 700000, Vietnam  
> <sup>2</sup>Faculty of Information Technology, Ho Chi Minh City Open University, 97 Vo Van Tan Street, Ho Chi Minh City 700000, Vietnam  
> <sup>\*</sup>Corresponding Authors: `lengocbich@iuh.edu.vn`; `phamthithuhien@iuh.edu.vn`

Official repository: <https://github.com/Thi-Thu-Hien-Pham/ColoPola-Minimal-Mueller>

---

## Overview & Key Findings

Conventional deep learning pipelines for Mueller matrix (MM) histopathology stack all 36 raw polarization-state intensity frames (`6 PSG × 6 PSA`) or full 15-element normalized Mueller tensors—inflating first-layer convolutional weights 12-fold (`112,896` vs. `9,408` stem weights in DenseNet-121), discarding three-channel ImageNet RGB priors, and introducing inter-channel noise dilution from weakly contrasting off-diagonal terms.

Across **405 controlled GPU training runs** (`335` primary benchmark runs across `67` configurations × `5` seeds `{42, 123, 456, 789, 2024}`, plus `70` supplementary control runs) and `10` classical ML baselines on the **572-slice ColoPola cohort** (`288` normal colon mucosa, `284` colorectal adenocarcinoma; `20,592` raw frames at 633 nm), this repository reproduces all primary and mechanistic results:

1. **Physical Condensation & Acquisition Reduction**: Isolating the diagonal linear depolarization pair `[m22, m33]` eliminates circular retarder states (`R`, `L`), reducing sequential optical acquisition by **55.6%** (`36 → 16` linear `4 × 4` projections `{H, V, P, M} × {H, V, P, M}` for the upper-left `3 × 3` linear submatrix) or **77.8%** (`36 → 8` co-/cross-polarized linear projections `{HH, HV, VH, VV, PP, PM, MP, MM}`, reproducing 36-state `[m22, m33]` bit-exactly at native `900 × 900` resolution with `0.0` maximum pixel difference) and shrinking input tensor memory **12–18×**.
2. **Diagnostic Hierarchy on DenseNet-121**: Under the official `365 / 92 / 115` split (`575` pooled test decisions across 5 seeds), `[m22, m33]` achieves **99.48% ± 0.78%** accuracy (`100.00%` sensitivity, `0` false negatives, `ROC-AUC = 1.0000`) and `[m22, m33, m44]` achieves **99.48% ± 0.48%** (`ROC-AUC = 1.0000`), significantly outperforming Raw 36 States (**97.39% ± 0.61%**, exact McNemar $p = 0.0075$, Holm–Bonferroni $p_{\text{HB}} = 0.0377$, DeLong $p = 0.0113$), Full 15 Mueller (**93.57% ± 0.99%**, McNemar $p = 1.08 \times 10^{-9}$), Lu–Chipman `[Δ, R, D]` (**98.09% ± 1.67%**), MMT `[Δ, b, t]` (**97.74% ± 0.99%**), and 30D Random Forest (**96.35% ± 0.39%**).
3. **Third-Channel RGB Stem Engineering & True Zero-Padding**: Across 13 third-channel completion candidates for `[m22, m33]`, true algebraic zero-padding (`c3 = 0.0` in `[-1, +1]` space, avoiding the `-1.0` bias artifact of naive uint8 zero-padding) ties for peak accuracy at **99.65% ± 0.48%** (`AUC = 1.0000`) alongside retardance `m43`, normalized transmission `+1.0` (`m11`), and a variance-scaled (`√(3/2)`) native 2-channel sliced stem.
4. **Biophysical Remodeling & Admissibility Audit**: Full-cohort double-precision (`float64`) auditing across all 572 slices confirms zero `NaN`/`Inf` pixels, localizes minor unit-diattenuation violations (`D > 1`: mean `4.96%`, median `2.97%` of pixels) to low-transmission slide margins (`M11 < 5%` of slice peak), and links adenocarcinoma contrast to a **34.6% reduction** in Lu–Chipman total retardance $R$ (`0.959 → 0.628 rad`) alongside **39.2%** and **27.6%** reductions in intra-slice `m22` and `m33` spatial standard deviation.
5. **Cross-Architecture Pareto Frontier & Causal Pretraining Synergy**: Pretrained **MambaOut-T** (`99.13% ± 0.87%` at **9.22 ms** synchronized FP32 batch-1 GPU latency) and **DenseNet-121** (`99.48% ± 0.78%` at **21.00 ms**) define the accuracy–latency Pareto frontier across CNNs, Vision Transformers (`Swin-T`, `DeiT-T`), and State-Space Models (`VisionMamba-SS2D`). Same-backbone scratch controls (`pretrained=False`, identical $\eta_0 = 2 \times 10^{-4}$) drop DenseNet-121 `[m22, m33]` to `88.17% ± 0.48%` and MambaOut-T `[m22, m33]` to `68.52% ± 9.35%`, causally isolating three-channel ImageNet stem synergy.
6. **Rigorous Mechanistic & Governance Controls**:
   - **Specimen-Prefix-Disjoint 5-Fold StratifiedGroupKFold (`254` root prefixes, `N = 572` out-of-fold)**: Eliminating all root-prefix overlap across train/val/test folds confirms `[m22, m33]` retains the top accuracy (**95.27% ± 5.84%**, `4` FN vs. `18` FN for Raw 36) and statistically significant ROC-AUC superiority (**0.9973** vs. `0.9834` Raw 36, DeLong $p = 0.00095$; vs. `0.9731` Full 15, $p = 0.00011$).
   - **Preprocessing Parity, Foreground Masking & Polarizer Robustness**: Unstretched physical `float32` `[m22, m33]` reaches **99.13% ± 0.61%** (vs. `97.22% ± 0.73%` for stretched Lu–Chipman); masking dark borders (`M11 < 5%` set to `0.0`) yields **99.83% ± 0.39%** (`AUC = 1.0000`); and native 8-state linear re-inversion maintains `ROC-AUC = 0.9929–0.9946` across `±2.0°` PSG/PSA angular misalignment.

---

## Summary Benchmark Tables

### Controlled 5-Seed Benchmark on DenseNet-121 & Classical Baselines (Official Split, $N = 115$ Test)

| Input Representation | Channels | Test Acc (%) | Sensitivity (%) | Specificity (%) | F1-Score | ROC-AUC | Mean Errors (FP+FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **True Zero-Pad `[m22, m33, 0.0]`** *(Table 4)* | 3 | **99.65 ± 0.48** | 99.65 ± 0.78 | **99.66 ± 0.77** | **0.9965** | **1.0000** | **0.4** (0.2+0.2) |
| **Native 2-Ch Stem / `[m22, m33, +1.0]`** *(Table 4)* | 2 / 3 | **99.65 ± 0.48** | **100.00 ± 0.00** | 99.31 ± 0.94 | **0.9965** | **1.0000** | **0.4** (0.4+0.0) |
| **Linear Depol Pair `[m22, m33]`** *(Table 3)* | 2 (eff 3) | **99.48 ± 0.78** | **100.00 ± 0.00** | 98.97 ± 1.54 | 0.9948 | **1.0000** | 0.6 (0.6+0.0) |
| **Depol Triplet `[m22, m33, m44]`** *(Table 3)* | 3 | **99.48 ± 0.48** | 99.30 ± 0.96 | **99.66 ± 0.77** | 0.9947 | **1.0000** | 0.6 (0.2+0.4) |
| Single Element `m22` | 1 (eff 3) | 99.30 ± 0.73 | 99.30 ± 1.57 | 99.31 ± 0.94 | 0.9930 | 0.9995 | 0.8 (0.4+0.4) |
| Depol–Retard `[m22, m33, m34]` | 3 | 98.43 ± 1.43 | **100.00 ± 0.00** | 96.90 ± 2.83 | 0.9846 | 0.9999 | 1.8 (1.8+0.0) |
| Lu–Chipman `[Δ, R, D]` | 3 | 98.09 ± 1.67 | 97.54 ± 2.00 | 98.62 ± 2.25 | 0.9806 | 0.9975 | 2.2 (0.8+1.4) |
| MMT `[Δ, b, t]` | 3 | 97.74 ± 0.99 | 98.60 ± 1.47 | 96.90 ± 0.77 | 0.9774 | 0.9982 | 2.6 (1.8+0.8) |
| ColoPola Raw 36 States | 36 | 97.39 ± 0.61 | 97.89 ± 1.47 | 96.90 ± 2.25 | 0.9739 | 0.9965 | 3.0 (1.8+1.2) |
| RandomForest-500 (30D Spatial Stats) | 30D | 96.35 ± 0.39 | 96.14 ± 0.78 | 96.55 ± 0.00 | 0.9631 | 0.9975 | 4.2 (2.0+2.2) |
| RBF-SVM (30D Spatial Stats) | 30D | 93.91 ± 0.00 | 96.49 ± 0.00 | 91.38 ± 0.00 | 0.9402 | 0.9794 | 7.0 (5.0+2.0) |
| Full 15 Mueller `[m12..m44]` | 15 | 93.57 ± 0.99 | 94.74 ± 1.24 | 92.41 ± 2.89 | 0.9360 | 0.9889 | 7.4 (4.4+3.0) |

### Cross-Architecture Pareto Frontier (5 Seeds, Synchronized FP32 Batch-1 GPU Latency)

| Architecture | Initialization | Top Minimal Input | Params (M) | Test Acc (%) | Raw 36 Acc (%) | Full 15 Acc (%) | Latency (ms/slice) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DenseNet-121** | ImageNet Pretrained | `[m22, m33]` / `[m22, m33, m44]` | 6.96 | **99.48 ± 0.78** | 97.39 ± 0.61 | 93.57 ± 0.99 | 21.00 ± 0.59 |
| **MambaOut-T** | ImageNet Pretrained | `[m22, m33, m44]` (`[m22, m33]`: 98.61%) | 24.24 | **99.13 ± 0.87** | 95.30 ± 1.32 | 94.09 ± 1.89 | **9.22 ± 1.41** |
| **Swin-T** | ImageNet Pretrained | Single `m22` (cyclic 3-ch) | 27.52 | **94.09 ± 2.41** | 91.13 ± 2.78 | 89.04 ± 3.05 | 15.01 ± 0.42 |
| **DeiT-T** | ImageNet Pretrained | `[m22, m33, m44]` | 5.52 | **93.04 ± 1.74** | 89.57 ± 1.94 | 89.22 ± 2.99 | **7.22 ± 0.26** |
| **VisionMamba-SS2D** | Scratch Control | `[m22, m33, m34]` | 1.30 | 84.52 ± 2.56 | 87.30 ± 3.62 | 78.61 ± 2.00 | 68.17 ± 8.30 |

---

## Repository Structure

```text
ColoPola-Minimal-Mueller/
├── pyproject.toml                             # Package metadata and dependencies
├── requirements.txt                           # Core runtime packages
├── LICENSE                                    # MIT License
├── README.md
├── splits/
│   ├── train.txt                              # Official ColoPola train split (365 slices: 184 normal, 181 cancer)
│   ├── valid.txt                              # Official ColoPola validation split (92 slices: 46 normal, 46 cancer)
│   └── test.txt                               # Official ColoPola held-out test split (115 slices: 58 normal, 57 cancer)
├── src/colopola_mm/
│   ├── physics/
│   │   ├── mueller.py                         # Float64 36-state Stokes-Mueller inversion, MMT & exact Lu-Chipman decomposition
│   │   └── stokes.py                          # 8-state linear re-inversion, parity check & polarizer misalignment simulator
│   ├── models/
│   │   ├── adapters.py                        # MuellerChannelAdapter (cyclic RGB, zero-pad 0.0, +1.0, sliced 2-ch & √(3/C) stems)
│   │   ├── exact_ss2d.py                      # Exact 4-directional 2D selective state-space scan (SS2D)
│   │   └── backbones.py                       # DenseNet-121, Swin-T, DeiT-T, MambaOut-T, VisionMamba-SS2D factory
│   ├── training/
│   │   └── engine.py                          # Unified 5-seed BF16-train / FP32-eval loop with D4 dihedral augmentation
│   └── evaluation/
│       └── stats.py                           # Wilson CI, Student-t CI, exact McNemar, paired-t, DeLong, Holm-Bonferroni, BH-FDR
├── scripts/
│   ├── 01_compute_mueller_matrices.py         # Step 1: Reconstruct 16 Mueller PNGs, 4x4 CSVs & MMT summaries from 36 raw frames
│   ├── 02_prepare_and_audit_data.py           # Step 2: Build 224x224 tensor caches (.npy) & full-cohort physical audit JSON
│   ├── 03_train_unified_5seed_benchmark.py    # Step 3: Primary 5-seed benchmark (335 GPU runs + 30D RF/SVM + FP32 latency)
│   ├── 04_train_ablation_controls.py          # Step 4: Official-split controls (45 GPU runs: preproc parity, scratch, M11>=5% mask)
│   ├── 05_train_groupkfold.py                 # Step 5: Nested 5-fold StratifiedGroupKFold across 254 disjoint specimen prefixes (25 runs)
│   ├── 06_eval_native_robustness.py           # Step 6: Native 900x900 8-state parity, shot-noise (0-10%) & angle (±2.0°) sweeps
│   ├── 07_eval_statistical_tests.py           # Step 7: Student-t / Wilson 95% CIs, paired-t, exact McNemar & DeLong tests
│   └── 08_eval_validation_and_error_audit.py  # Step 8: Locked Val (N=92) concordance, Holm-Bonferroni / BH-FDR & slice error audit
└── tests/
    ├── test_physics.py                        # Stokes-Mueller, 8-state parity, Lu-Chipman & MMT unit tests
    ├── test_stats.py                          # McNemar, DeLong, Wilson CI & multiplicity adjustment tests
    └── test_models_and_cli.py                 # Stem adapters, all 5 architectures & CLI smoke tests
```

---

## Installation

Python `>= 3.10` and a CUDA-capable GPU (experiments in the paper used Python `3.11`, PyTorch `2.6.0+cu124`, CUDA `12.4` on a single NVIDIA GeForce RTX 4060 Ti 16 GB) are recommended.

```bash
pip install -r requirements.txt
pip install -e .
```

---

## Dataset Preparation

1. Download the public **ColoPola** colorectal histological polarimetry dataset (`N = 572` de-identified 5-μm unstained tissue sections on quartz slides across `36` 633 nm polarization states; `20,592` raw frames) from Zenodo:
   - **Zenodo Archive**: <https://doi.org/10.5281/zenodo.10068018>
   - **Companion Benchmark Repo**: <https://github.com/haile493/Colorectal-cancer-detection-using-ColoPola-dataset>
2. Arrange the raw 36-state folders (`HH`..`VV`) under `data/raw` and the normalized Mueller element folders (`m11.png`..`m44.png`) under `data/mueller` (or generate `data/mueller` directly from `data/raw` via `scripts/01_compute_mueller_matrices.py`):

```text
data/
├── raw/
│   ├── cancer/<sample_id>/<HH..VV>.png
│   └── normal/<sample_id>/<HH..VV>.png
└── mueller/                                   # Optional if generated in Step 1
    ├── cancer/<sample_id>/<m11..m44>.png
    └── normal/<sample_id>/<m11..m44>.png
```

The official slice-level split manifests (`365` train / `92` validation / `115` held-out test) are tracked in `splits/`.

> **Note on Split Governance**: Preserving the published `365 / 92 / 115` ColoPola partition enables strict apples-to-apples comparison against the published 36-state benchmark (Tables 1–5). Because `76/115` test slices (`66.1%`) share root specimen prefixes with train/validation slices across orthogonal (`xOz`, `xOy`, `yOz`) block planes and patient-level IDs are not included in the public release, use `scripts/05_train_groupkfold.py` to reproduce the nested 5-fold specimen-prefix-disjoint `StratifiedGroupKFold` evaluation (`254` unique root prefixes, Table 6).

---

## End-to-End Reproducible Pipeline

Every script accepts `--help` for custom directory paths. Running Steps 1–8 sequentially reproduces every table, metric, confidence interval, and hypothesis test reported in the manuscript and Supplementary Material:

```bash
# Step 1 (Optional): Recompute 16 normalized Mueller PNGs, 4x4 CSVs, and MMT summaries from 36 raw frames
python scripts/01_compute_mueller_matrices.py \
    --data-dir data/raw \
    --save-dir data/mueller

# Step 2: Build 224x224 tensor caches (.npy) and run the 572-slice float64 physical admissibility audit (Table S1)
python scripts/02_prepare_and_audit_data.py \
    --raw-dir data/raw \
    --mm-dir data/mueller \
    --splits-dir splits \
    --cache-dir cache/cache_224 \
    --output-dir outputs

# (Optional) Quick 1-epoch smoke verification across all 5 neural architectures
python scripts/03_train_unified_5seed_benchmark.py \
    --cache-dir cache/cache_224 \
    --output-dir outputs \
    --dry-run

# Step 3: Primary 5-seed benchmark — 67 configs x 5 seeds (335 GPU runs), 30D RF/SVM, and batch-1 FP32 latency (Tables 2–5, S2–S3)
python scripts/03_train_unified_5seed_benchmark.py \
    --cache-dir cache/cache_224 \
    --output-dir outputs

# Step 4: Controlled official-split ablations — preprocessing parity, same-backbone scratch, M11>=5% masking (45 GPU runs; Table 6, S8)
python scripts/04_train_ablation_controls.py \
    --cache-dir cache/cache_224 \
    --output-dir outputs \
    --ckpt-dir outputs/checkpoints

# Step 5: Specimen-prefix-disjoint 5-fold nested StratifiedGroupKFold across 254 root prefixes (25 GPU runs; Table 6, S6)
python scripts/05_train_groupkfold.py \
    --cache-dir cache/cache_224 \
    --output-dir outputs

# Step 6: Native-resolution (900x900) 8-state bit-exact parity, shot-noise (0–10%) & polarizer angle (±2.0°) sweeps (Table 6, S8)
python scripts/06_eval_native_robustness.py \
    --raw-dir data/raw \
    --cache-dir cache/cache_224 \
    --output-dir outputs

# Step 7: Compute 5-seed Student-t CIs, pooled Wilson 95% CIs (N=575), paired t-tests, exact McNemar, and DeLong tests
python scripts/07_eval_statistical_tests.py \
    --output-dir outputs

# Step 8: Locked validation-set (N=92) concordance, Holm-Bonferroni / BH-FDR multiplicity tables, and slice-level error audit (Tables S4–S5, S7)
python scripts/08_eval_validation_and_error_audit.py \
    --cache-dir cache/cache_224 \
    --output-dir outputs
```

### Generated Artifacts in `outputs/`

| Output File | Description | Manuscript Mapping |
| :--- | :--- | :--- |
| `dataset_physical_audit.json` | 572-slice `float64` Mueller statistics, `D > 1` admissibility, Lu–Chipman & MMT shifts | Sec. 4.1–4.2, Fig. 2, Table S1 |
| `unified_5seed_all_runs.csv` | Per-seed metrics across all 335 primary GPU runs + classical ML baselines | Tables 2–5, Table S4 |
| `unified_5seed_predictions.json` | Pooled test targets, logits, and probabilities (`5 × 115 = 575` decisions per config) | Sec. 5.2–5.5, Fig. S3 |
| `ablation_controls_all_runs.csv` / `*_summary.json` | Preprocessing parity, scratch controls, `M11 ≥ 5%` masking, and 8-state noise/angle sweeps | Sec. 5.6, Fig. 7, Tables 6 & S8 |
| `groupkfold_all_folds.csv` / `*_summary.json` | Fold-by-fold and out-of-fold (`N = 572`) metrics across 254 disjoint specimen prefixes | Sec. 5.6, Fig. S2, Tables 6 & S6 |
| `unified_statistical_tests.json` | 95% Student-$t$ & Wilson CIs, paired $t$-test, exact McNemar, and correlated DeLong $p$-values | Sec. 5.3–5.5 |
| `validation_and_error_audit.json` | Spearman validation–test concordance, Holm–Bonferroni / BH-FDR $p$-values, and misclassified slice audit | Sec. 5.3, Fig. S1, Tables S4, S5, S7 |

---

## Unit Tests

Run the test suite verifying Stokes–Mueller algebra, 8-state linear re-inversion parity, Lu–Chipman / MMT decompositions, stem channel adapters, model forward passes, and exact statistical tests:

```bash
pytest tests/ -v
```

---

## Citation

If you use this codebase or build upon our findings, please cite our manuscript and the original ColoPola dataset:

```bibtex
@article{nguyen2026minimal_mueller,
  title   = {Optimal Minimal Mueller Matrix Element Combinations for High-Accuracy, Acquisition-Efficient Deep Learning in Colorectal Cancer Histopathology},
  author  = {Nguyen, Thai-Chau and Le, Thanh-Hai and Le, Ngoc-Bich and Pham, Thi-Thu-Hien},
  year    = {2026},
  url     = {https://github.com/Thi-Thu-Hien-Pham/ColoPola-Minimal-Mueller}
}

@article{pham2025colopola,
  title   = {{ColoPola}: A polarimetric imaging dataset for colorectal cancer detection},
  author  = {Pham, Thi-Thu-Hien and Vo, Quoc-Hoang-Quyen and Nguyen, Thao-Vi and Nguyen, Thanh-Hai and Phan, Quoc-Hung and Le, Thanh-Hai},
  journal = {GigaScience},
  volume  = {14},
  pages   = {giaf120},
  year    = {2025},
  doi     = {10.1093/gigascience/giaf120}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
