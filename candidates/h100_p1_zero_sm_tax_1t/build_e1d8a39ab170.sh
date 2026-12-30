#!/usr/bin/env bash
set -euo pipefail
ARCH="${CUDA_ARCH:-sm_80}"
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[1/2] Compiling LD_PRELOAD hook shim (gcc -Wall -Wextra -Werror)..."
gcc -shared -fPIC -O2 -Wall -Wextra -Werror \
    "$DIR/hook_shim_e1d8a39ab170.c" -ldl -o "$DIR/libhook_shim_e1d8a39ab170.so"

echo "[2/2] Compiling CUDA side scheduler runtime (arch=$ARCH)..."
nvcc -shared -Xcompiler -fPIC -O3 -arch="$ARCH" -maxrregcount=16 \
    "$DIR/candidate_e1d8a39ab170_P1_persistent_hook.cu" -o "$DIR/libcandidate_e1d8a39ab170.so" -lcuda

echo "Built: $DIR/libcandidate_e1d8a39ab170.so and $DIR/libhook_shim_e1d8a39ab170.so"
