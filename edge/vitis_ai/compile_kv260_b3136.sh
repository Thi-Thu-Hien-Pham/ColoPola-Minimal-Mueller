#!/usr/bin/env bash
set -euo pipefail

# Compile Vitis AI quantized *_int.xmodel files for Kria KV260 DPUCZDX8G_ISA1_B3136.
WORKSPACE="${1:-/workspace}"
ARCH_JSON="${WORKSPACE}/edge/configs/kv260_dpu_b3136_arch.json"

MODELS=(
  "densenet121_m22m33"
  "densenet121_m22"
  "densenet121_m22m33_phys"
  "resnet18_m22m33"
  "mobilenetv2_m22m33"
  "dpu_polar_net_m22m33"
  "dpu_polar_net_m22"
)

for M in "${MODELS[@]}"; do
  QUANT_DIR="${WORKSPACE}/artifacts/quantized_vai/${M}"
  OUT_DIR="${WORKSPACE}/artifacts/xmodels/${M}"
  XMODEL_IN="$(find "${QUANT_DIR}" -maxdepth 1 -name '*_int.xmodel' | head -n 1)"
  if [ -z "${XMODEL_IN}" ]; then
    echo "[ERROR] No *_int.xmodel found in ${QUANT_DIR}"
    exit 1
  fi
  mkdir -p "${OUT_DIR}"
  echo "=== Compiling ${M} -> DPUCZDX8G_ISA1_B3136 (0x101000016010406) ==="
  vai_c_xir \
    -x "${XMODEL_IN}" \
    -a "${ARCH_JSON}" \
    -o "${OUT_DIR}" \
    -n "${M}"
done

echo "All compiled .xmodel files placed under ${WORKSPACE}/artifacts/xmodels/"
