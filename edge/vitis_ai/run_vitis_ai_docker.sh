#!/usr/bin/env bash
set -euo pipefail

# Run inside WSL2 Ubuntu or a Linux host with Docker installed.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VAI_IMAGE="${VAI_IMAGE:-xilinx/vitis-ai-cpu:2.5}"

MODELS=(
  "densenet121_m22m33"
  "densenet121_m22"
  "densenet121_m22m33_phys"
  "resnet18_m22m33"
  "mobilenetv2_m22m33"
  "dpu_polar_net_m22m33"
  "dpu_polar_net_m22"
)

echo "Using Vitis AI image: ${VAI_IMAGE}"
echo "Repository root: ${REPO_ROOT}"

docker run --rm -v "${REPO_ROOT}:/workspace" "${VAI_IMAGE}" bash -lc "
  set -e
  source /opt/vitis_ai/conda/etc/profile_d/conda.sh 2>/dev/null || source /opt/vitis_ai/conda/etc/profile.d/conda.sh
  conda activate vitis-ai-pytorch
  for M in ${MODELS[*]}; do
    echo \"=== Quantizing \${M} ===\"
    python3 /workspace/edge/vitis_ai/quantize_vai_pytorch.py --model \"\${M}\" --workspace /workspace
  done
  bash /workspace/edge/vitis_ai/compile_kv260_b3136.sh /workspace
"
