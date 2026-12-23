# ColoPola-Minimal-Mueller (v2.0.0)

Source code, hardware kernels, Vitis AI compilation scripts, and verified benchmark logs for:

> **Physics-Guided Minimal Linear Mueller Matrix Polarimetry and Real-Time FPGA Acceleration for Label-Free Colorectal Cancer Histopathology**
>
> Thai-Chau Nguyen<sup>1</sup>, Thanh-Hai Le<sup>2</sup>, Ngoc-Bich Le<sup>1,*</sup>, Thi-Thu-Hien Pham<sup>1,*</sup>
>
> <sup>1</sup>Faculty of Electronics Technology, Industrial University of Ho Chi Minh City, 12 Nguyen Van Bao Street, Hanh Thong Ward, Ho Chi Minh City 700000, Vietnam
> <sup>2</sup>Faculty of Information Technology, Ho Chi Minh City Open University, 97 Vo Van Tan Street, Ho Chi Minh City 700000, Vietnam
> <sup>*</sup>Corresponding Authors: `lengocbich@iuh.edu.vn`, `phamthithuhien@iuh.edu.vn`

---

## Headline Results Summary

| Setting | Configuration | Accuracy | Throughput / Latency | Whole-Board Energy |
| :--- | :--- | :---: | :---: | :---: |
| **Workstation (5-seed, RTX 4060 Ti)** | DenseNet-121 `[m22, m33]` | `99.48% ± 0.78%` | `21.00 ms` (FP32, bs=1) | — |
| **Workstation (5-seed, RTX 4060 Ti)** | DenseNet-121 `[m22, m33, 0.0]` | `99.65% ± 0.48%` | `21.00 ms` (FP32, bs=1) | — |
| **Workstation (5-seed, RTX 4060 Ti)** | MambaOut-T `[m22, m33, m44]` | `99.13% ± 0.87%` | `9.22 ms` (FP32, bs=1) | — |
| **Kria KV260 Edge (NEON + DPU INT8)** | ResNet-18 (`[m22, m33]`, 8-st) | `99.13%` | `55.8 FPS` (`17.9 ms`) | `124.8 mJ/sample` |
| **Kria KV260 Edge (NEON + DPU INT8)** | DPUPolarNet (`m22`, 4-st, 0.77M) | `98.26%` | `91.7 FPS` (`10.9 ms`) | `66.1 mJ/sample` |
| **Kria KV260 Edge (NEON + DPU INT8)** | MobileNetV2 (`[m22, m33]`, 8-st) | `57.39%` *(PTQ collapse)* | `56.8 FPS` (`17.6 ms`) | `109.5 mJ/sample` |

---

## Repository Structure

```text
ColoPola-Minimal-Mueller/
├── pyproject.toml                             # Package metadata (v2.0.0) & [edge]/[dev] extras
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
│   │   └── stokes.py                          # 8-state linear re-inversion & angular misalignment simulator
│   ├── models/
│   │   ├── adapters.py                        # MuellerChannelAdapter & cyclic RGB weight stem adaptation
│   │   ├── dpu_polar_net.py                   # DPUCZDX8G-native DPUPolarNet (773,730 params)
│   │   ├── exact_ss2d.py                      # Exact 4-directional 2D selective state-space scan (SS2D)
│   │   └── backbones.py                       # DenseNet-121, Swin-T, DeiT-T, MambaOut-T, VisionMamba-SS2D
│   ├── edge/
│   │   ├── pipeline.py                        # Naive/OpenCV reduced-state preprocessing pipelines
│   │   ├── neon_wrapper.py                    # Zero-allocation ctypes wrapper for libpolar_neon.so
│   │   └── power.py                           # On-board INA260 Linux hwmon power monitor
│   ├── training/
│   │   └── engine.py                          # Unified 5-seed BF16/FP32 training & evaluation loop
│   └── evaluation/
│       └── stats.py                           # Wilson CI, Student-t CI, McNemar, DeLong, Holm, BH-FDR
├── scripts/
│   ├── 01_compute_mueller_matrices.py         # Step 1: Compute 16 Mueller PNGs & 4x4 CSVs from 36 raw states
│   ├── 02_prepare_and_audit_data.py           # Step 2: Build 224x224 tensor caches & physical audit JSON
│   ├── 03_train_unified_5seed_benchmark.py    # Step 3: Unified 5-seed deep + classical ML + latency benchmark
│   ├── 04_train_ablation_controls.py          # Step 4: Preprocessing parity, scratch, masking & noise/angle
│   ├── 05_train_groupkfold.py                 # Step 5: Specimen-prefix disjoint 5-fold StratifiedGroupKFold
│   ├── 06_eval_native_robustness.py           # Step 6: Native 900x900 8-state parity & perturbations
│   ├── 07_eval_statistical_tests.py           # Step 7: CIs, paired t-test, exact McNemar & DeLong tests
│   ├── 08_eval_validation_and_error_audit.py  # Step 8: Validation concordance, multiplicity & error audit
│   ├── 09_train_and_export_edge_models.py     # Step 9: 3-seed edge training, distillation, ONNX FP32/INT8 export
│   └── 10_requantize_onnx_int8.py             # Step 10: Validation-selected per-channel static INT8 requantization
├── edge/
│   ├── cpp/
│   │   ├── polar_neon.cpp                     # Fused C++17 ARM NEON kernel (BGR->R, area resize, NHWC int8)
│   │   └── Makefile                           # Builds libpolar_neon.so on KV260 aarch64
│   ├── configs/
│   │   └── kv260_dpu_b3136_arch.json          # DPUCZDX8G_ISA1_B3136 fingerprint (0x101000016010406)
│   ├── vitis_ai/
│   │   ├── quantize_vai_pytorch.py            # Vitis AI 2.5 PyTorch PTQ / fast fine-tuning script
│   │   ├── compile_kv260_b3136.sh             # vai_c_xir compiler script for KV260 B3136 DPU
│   │   ├── run_vitis_ai_docker.sh             # Host Docker driver for quantization + compilation
│   │   └── build_kv260_dpu_runner_image.sh    # Board Docker image layering numpy/OpenCV on smartcam:2022.1
│   ├── kv260/
│   │   ├── benchmark_kv260_cpu.py             # On-device ARM Cortex-A53 ONNX RT + preprocessing benchmark
│   │   ├── benchmark_kv260_neon.py            # On-device C++/NEON parity, scaling & streaming benchmark
│   │   └── benchmark_kv260_dpu.py             # On-device DPU inference & PS->PL pipelined benchmark
│   ├── docs/
│   │   └── KV260_DPU_DEPLOYMENT_GUIDE.md      # Step-by-step AMD Kria KV260 deployment guide
│   └── results/                               # All 17 verified raw CSV/JSON logs from PC & KV260
└── tests/
    ├── test_physics.py
    ├── test_stats.py
    ├── test_models_and_cli.py
    └── test_edge.py                           # DPUPolarNet, edge pipelines, power fallback, results & privacy audit
```

---

## Installation

Python >= 3.10 and PyTorch with CUDA support are recommended.

```bash
pip install -r requirements.txt
pip install -e .

# Optional extras for ONNX export/quantization and running tests
pip install -e ".[edge,dev]"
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

## Reproducible Workstation Pipeline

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

## Reproducible Edge Deployment Pipeline (AMD Kria KV260)

See [`edge/docs/KV260_DPU_DEPLOYMENT_GUIDE.md`](edge/docs/KV260_DPU_DEPLOYMENT_GUIDE.md) for complete board setup details.

```bash
# 10. Train 3-seed edge candidates (incl. distilled DPUPolarNet), export FP32 ONNX & static INT8
python scripts/09_train_and_export_edge_models.py --cache-dir cache/cache_224 --raw-dir data/raw --output-dir outputs/edge

# 11. Validation-selected per-channel vs. per-tensor static INT8 requantization
python scripts/10_requantize_onnx_int8.py --cache-dir cache/cache_224 --onnx-dir outputs/edge/artifacts/onnx --output-dir outputs/edge

# 12. Quantize & compile DPUCZDX8G_ISA1_B3136 .xmodel artifacts (WSL2/Linux Docker)
bash edge/vitis_ai/run_vitis_ai_docker.sh

# 13. On the Kria KV260 board: compile ARM NEON kernel and run CPU/NEON/DPU benchmarks
cd edge/cpp && make && cp libpolar_neon.so ../../
python3 edge/kv260/benchmark_kv260_cpu.py --root-dir ~/colopola_edge
python3 edge/kv260/benchmark_kv260_neon.py --root-dir ~/colopola_edge
# (Inside colopola-dpu-runner:2022.1 container after `sudo xmutil loadapp kv260-smartcam`)
python3 /workspace/benchmark_kv260_dpu.py
```

All 17 raw CSV/JSON logs underlying Manuscript (Table 7, Figure 8, and Supplementary Tables S13–S16) are archived under `edge/results/`.

---

## Unit Tests

```bash
pytest tests/ -v
```

---

## License

Released under the [MIT License](LICENSE).
