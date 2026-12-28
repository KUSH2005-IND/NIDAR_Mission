#!/usr/bin/env bash
set -euo pipefail
ONNX="${1:-models/yolo26n_640.onnx}"
ENGINE="${2:-models/yolo26n_640_pure.engine}"
TRTEXEC="/usr/src/tensorrt/bin/trtexec"
[[ -f "$ONNX" ]] || { echo "Missing ONNX: $ONNX" >&2; exit 1; }
"$TRTEXEC" --onnx="$ONNX" --saveEngine="$ENGINE" --fp16
ls -lh "$ENGINE"
