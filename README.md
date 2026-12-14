# ColoPola-Minimal-Mueller

Source code for data preprocessing, polarimetric modeling, multi-seed training, robustness controls, and statistical evaluation for:

> **Optimal Minimal Mueller Matrix Element Combinations for High-Accuracy, Acquisition-Efficient Deep Learning in Colorectal Cancer Histopathology**
>
> Thai-Chau Nguyen<sup>1</sup>, Thanh-Hai Le<sup>2</sup>, Ngoc-Bich Le<sup>1,*</sup>, Thi-Thu-Hien Pham<sup>1,*</sup>
>
> <sup>1</sup>Faculty of Electronics Technology, Industrial University of Ho Chi Minh City, Ho Chi Minh City 700000, Vietnam
> <sup>2</sup>Faculty of Information Technology, Ho Chi Minh City Open University, Ho Chi Minh City, Vietnam
> <sup>*</sup>Corresponding Authors: `lengocbich@iuh.edu.vn`, `phamthithuhien@iuh.edu.vn`

Official repository URL: <https://github.com/Thi-Thu-Hien-Pham/ColoPola-Minimal-Mueller>

---

## Repository Structure

```text
ColoPola-Minimal-Mueller/
├── pyproject.toml
├── requirements.txt
├── LICENSE
├── README.md
├── splits/
│   ├── train.txt                              # Official ColoPola train split (365 slices)
│   ├── valid.txt                              # Official ColoPola validation split (92 slices)
│   └── test.txt                               # Official ColoPola test split (115 slices)
├── src/colopola_mm/
│   ├── physics/
│   │   ├── mueller.py                         # 36-state Mueller inversion, MMT, Lu-Chipman decomposition
│   │   └── stokes.py                          # 8-state linear re-inversion and angular misalignment simulator
│   ├── models/
│   │   ├── adapters.py                        # MuellerChannelAdapter & cyclic RGB weight stem adaptation
│   │   ├── exact_ss2d.py                      # Exact 4-directional 2D selective state-space scan (SS2D)
│   │   └── backbones.py                       # DenseNet-121, Swin-T, DeiT-T, MambaOut-T, VisionMamba-SS2D
│   ├── training/
│   │   └── engine.py                          # Unified 5-seed BF16/FP32 training & evaluation loop
│   └── evaluation/
│       └── stats.py                           # Wilson CI, Student-t CI, McNemar, DeLong, Holm-Bonferroni, BH-FDR
├── scripts/
│   ├── 01_compute_mueller_matrices.py         # Step 1: Compute 16 Mueller PNGs & 4x4 CSVs from 36 raw states
│   ├── 02_prepare_and_audit_data.py           # Step 2: Build 224x224 tensor caches & physical audit JSON
│   ├── 03_train_unified_5seed_benchmark.py    # Step 3: Unified 5-seed deep + classical ML + latency benchmark
│   ├── 04_train_ablation_controls.py          # Step 4: Preprocessing parity, scratch, masking & noise/angle controls
│   ├── 05_train_groupkfold.py                 # Step 5: Specimen-prefix disjoint 5-fold StratifiedGroupKFold control
│   ├── 06_eval_native_robustness.py           # Step 6: Native-resolution (900x900) 8-state parity & perturbations
│   ├── 07_eval_statistical_tests.py           # Step 7: CIs, paired t-test, exact McNemar, and DeLong tests
│   └── 08_eval_validation_and_error_audit.py  # Step 8: Validation concordance, multiplicity correction & error audit
└── tests/
    ├── test_physics.py
    ├── test_stats.py
    └── test_models_and_cli.py
```

---

## Installation

Python >= 3.10 and PyTorch with CUDA support are recommended.

```bash
pip install -r requirements.txt
pip install -e .
```

---

## Dataset Setup

1. Download the public **ColoPola** colorectal histological polarimetry dataset from Zenodo:
   <https://doi.org/10.5281/zenodo.10068018>
2. Place the raw 36-state polarization folders (`HH`–`VV`) and normalized Mueller element folders (`m11.png`–`m44.png`) under `data/raw` and `data/mueller`:

```text
data/
├── raw/
│   ├── cancer/<sample_id>/<HH..VV>.png
│   └── normal/<sample_id>/<HH..VV>.png
└── mueller/                                   # Optional if generated via Step 1
    ├── cancer/<sample_id>/<m11..m44>.png
    └── normal/<sample_id>/<m11..m44>.png
```

The official slice-level split lists (365/92/115) are included under `splits/`.

---

## Reproducible Pipeline

All scripts support `--help` for custom path configuration.

```bash
# 1. (Optional) Recompute normalized 4x4 Mueller element images from 36 raw states
python scripts/01_compute_mueller_matrices.py --data-dir data/raw --save-dir data/mueller

# 2. Build 224x224 tensor caches and physical dataset audit
python scripts/02_prepare_and_audit_data.py --raw-dir data/raw --mm-dir data/mueller --splits-dir splits --cache-dir cache/cache_224 --output-dir outputs

# 3. Quick 1-epoch smoke verification across all 5 vision architectures
python scripts/03_train_unified_5seed_benchmark.py --cache-dir cache/cache_224 --output-dir outputs --dry-run

# 4. Run full unified 5-seed benchmark (67 configs x 5 seeds, classical ML, batch-1 latency)
python scripts/03_train_unified_5seed_benchmark.py --cache-dir cache/cache_224 --output-dir outputs

# 5. Run controlled ablations (preprocessing parity, scratch training, foreground masking, noise/angle)
python scripts/04_train_ablation_controls.py --cache-dir cache/cache_224 --output-dir outputs --ckpt-dir outputs/checkpoints

# 6. Run specimen-prefix disjoint 5-fold StratifiedGroupKFold control
python scripts/05_train_groupkfold.py --cache-dir cache/cache_224 --output-dir outputs

# 7. Evaluate native-resolution (900x900) 8-state parity and semi-empirical perturbations
python scripts/06_eval_native_robustness.py --raw-dir data/raw --cache-dir cache/cache_224 --output-dir outputs

# 8. Compute confidence intervals and paired significance tests (t-test, McNemar, DeLong)
python scripts/07_eval_statistical_tests.py --output-dir outputs

# 9. Compute validation concordance, Holm-Bonferroni / BH-FDR corrections, and slice error audit
python scripts/08_eval_validation_and_error_audit.py --cache-dir cache/cache_224 --output-dir outputs
```

---

## Unit Tests

```bash
pytest tests/ -v
```

---

## Publishing to GitHub

1. Create an empty repository named `ColoPola-Minimal-Mueller` under <https://github.com/Thi-Thu-Hien-Pham>.
2. Inside the `ColoPola-Minimal-Mueller` directory, initialize and push:

```bash
git init
git add .
git commit -m "Initial release: ColoPola minimal Mueller matrix preprocessing, training, and evaluation code"
git branch -M main
git remote add origin https://github.com/Thi-Thu-Hien-Pham/ColoPola-Minimal-Mueller.git
git push -u origin main
```

---

## License

Released under the [MIT License](LICENSE).
