#!/usr/bin/env bash
set -euo pipefail
ARCH="${CUDA_ARCH:-sm_80}"
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[1/2] Compiling LD_PRELOAD hook shim (gcc -Wall -Wextra -Werror)..."
gcc -shared -fPIC -O2 -Wall -Wextra -Werror \
    "$DIR/hook_shim_39b1dee2d2f4.c" -ldl -o "$DIR/libhook_shim_39b1dee2d2f4.so"

echo "[2/2] Compiling CUDA side scheduler runtime (arch=$ARCH)..."
nvcc -shared -Xcompiler -fPIC -O3 -arch="$ARCH" -maxrregcount=16 \
    "$DIR/candidate_39b1dee2d2f4_P2_green_ctx.cu" -o "$DIR/libcandidate_39b1dee2d2f4.so" -lcuda

echo "Built: $DIR/libcandidate_39b1dee2d2f4.so and $DIR/libhook_shim_39b1dee2d2f4.so"
