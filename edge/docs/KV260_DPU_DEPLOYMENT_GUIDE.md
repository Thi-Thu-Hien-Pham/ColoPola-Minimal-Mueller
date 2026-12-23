# Kria KV260 Edge Deployment Guide (`DPUCZDX8G_ISA1_B3136`)

This guide reproduces the AMD Kria KV260 deployment, ARM NEON preprocessing kernel, Vitis AI 2.5 INT8 quantization/compilation, and on-device `INA260` power benchmarks reported in the manuscript.

Verified target hardware configuration:
- **Board:** AMD Kria KV260 Vision AI Starter Kit (Zynq UltraScale+ MPSoC, quad-core Cortex-A53, Ubuntu 22.04, Linux 5.15)
- **DPU Core:** `DPUCZDX8G_ISA1_B3136` (300 MHz, inside `/lib/firmware/xilinx/kv260-smartcam/`)
- **Fingerprint:** `0x101000016010406` (`edge/configs/kv260_dpu_b3136_arch.json`)
- **Board Runtime:** `xilinx/smartcam:2022.1` (`vitis-ai-runtime 2.5.0`, `xir`, `vart`)

---

## 1. Train, Export FP32 ONNX, and Statically Quantize (Host Workstation)

```bash
# Train 3-seed edge candidates, save seed-42 checkpoints, calibration/test bundles, and ONNX models
python scripts/09_train_and_export_edge_models.py \
  --cache-dir cache/cache_224 \
  --raw-dir data/raw \
  --output-dir outputs/edge

# Optional: run per-channel vs. per-tensor validation-selected static INT8 requantization
python scripts/10_requantize_onnx_int8.py \
  --cache-dir cache/cache_224 \
  --onnx-dir outputs/edge/artifacts/onnx \
  --output-dir outputs/edge
```

---

## 2. Quantize & Compile `.xmodel` Files (WSL2 / Linux + Docker)

Run from the repository root inside Linux or WSL2 Ubuntu with Docker installed:

```bash
bash edge/vitis_ai/run_vitis_ai_docker.sh
```

This mounts the repository root at `/workspace` inside `xilinx/vitis-ai-cpu:2.5`, invokes `edge/vitis_ai/quantize_vai_pytorch.py` using the 128-sample calibration arrays in `artifacts/calib_data/`, and executes `edge/vitis_ai/compile_kv260_b3136.sh` (`vai_c_xir`) targeting `edge/configs/kv260_dpu_b3136_arch.json`. Compiled models are saved to `artifacts/xmodels/<model>/<model>.xmodel`.

---

## 3. Build the C++17 ARM NEON Preprocessing Kernel (On Kria KV260)

Transfer `edge/cpp/`, `edge/kv260/`, `edge/vitis_ai/build_kv260_dpu_runner_image.sh`, `src/colopola_mm/edge/`, `artifacts/xmodels/`, `artifacts/onnx/`, `artifacts/test_data/`, and the 10 raw verification folders listed in `edge/results/selected_10_raw_folders.json` to `~/colopola_edge/` on the board:

```bash
scp -r artifacts/xmodels/* ubuntu@<kv260-ip>:~/colopola_edge/xmodels/
```

On the KV260 (`ssh ubuntu@<kv260-ip>`), compile `libpolar_neon.so`:

```bash
cd ~/colopola_edge/cpp
make
cp libpolar_neon.so ~/colopola_edge/
```

---

## 4. Run On-Device CPU, NEON, and DPU Benchmarks (On Kria KV260)

```bash
# ARM Cortex-A53 ONNX Runtime baseline (FP32/INT8 + OpenCV preprocessing + INA260 power)
python3 ~/colopola_edge/benchmark_kv260_cpu.py --root-dir ~/colopola_edge

# C++17 ARM NEON preprocessing verification, thread scaling, and CPU+NEON streaming
python3 ~/colopola_edge/benchmark_kv260_neon.py --root-dir ~/colopola_edge

# Activate FPGA DPU overlay (once per reboot)
sudo xmutil unloadapp || true
sudo xmutil loadapp kv260-smartcam

# Build lightweight runner image adding numpy + opencv-python-headless onto xilinx/smartcam:2022.1
cd ~/colopola_edge
bash build_kv260_dpu_runner_image.sh

# Execute 115-sample DPU benchmark + ARM/NEON PS->PL 2-stage pipelined streaming
docker run --rm --privileged \
  -v /dev:/dev -v /sys:/sys -v ~/colopola_edge:/workspace \
  -v /lib/firmware/xilinx/kv260-smartcam/kv260-smartcam.xclbin:/usr/lib/dpu.xclbin:ro \
  -e XLNX_VART_FIRMWARE=/usr/lib/dpu.xclbin \
  --entrypoint python3 colopola-dpu-runner:2022.1 \
  -u /workspace/benchmark_kv260_dpu.py
```

Raw outputs matching our published benchmark logs (`edge/results/*.csv` and `*.json`) are written to `~/colopola_edge/results/`.
