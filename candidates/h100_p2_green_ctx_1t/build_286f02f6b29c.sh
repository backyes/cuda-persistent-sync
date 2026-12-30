#!/usr/bin/env bash
set -euo pipefail
ARCH="${CUDA_ARCH:-sm_80}"
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[1/2] Compiling LD_PRELOAD hook shim (gcc -Wall -Wextra -Werror)..."
gcc -shared -fPIC -O2 -Wall -Wextra -Werror \
    "$DIR/hook_shim_286f02f6b29c.c" -ldl -o "$DIR/libhook_shim_286f02f6b29c.so"

echo "[2/2] Compiling CUDA side scheduler runtime (arch=$ARCH)..."
nvcc -shared -Xcompiler -fPIC -O3 -arch="$ARCH" -maxrregcount=16 \
    "$DIR/candidate_286f02f6b29c_P2_green_ctx.cu" -o "$DIR/libcandidate_286f02f6b29c.so" -lcuda

echo "Built: $DIR/libcandidate_286f02f6b29c.so and $DIR/libhook_shim_286f02f6b29c.so"
