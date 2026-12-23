#!/usr/bin/env bash
set -euo pipefail

# Run ON THE KRIA KV260 BOARD to layer numpy and opencv-python-headless onto the
# pre-installed xilinx/smartcam:2022.1 container (which includes xir + vart 2.5).
cat <<'EOF' | docker build -t colopola-dpu-runner:2022.1 -
FROM xilinx/smartcam:2022.1
RUN pip3 install --no-cache-dir numpy opencv-python-headless
EOF
echo "Built colopola-dpu-runner:2022.1 cleanly!"
