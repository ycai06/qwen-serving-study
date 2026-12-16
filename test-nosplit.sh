#!/usr/bin/env bash
# Exercises actual Q8_0 matrix dimensions under the patched CUDA backend.
set -euo pipefail
cd "$(dirname "$0")"
binary=.work/nosplit-build/bin/test-backend-ops
for toggle in 0 1; do
    export GGML_CUDA_MMQ_NO_SPLIT_K="$toggle"
    echo "GGML_CUDA_MMQ_NO_SPLIT_K=$toggle"
    "$binary" test -b CUDA0 -o MUL_MAT -p '^type_a=q8_0,type_b=f32,m=2048,n=(64|340|448|512),k=4096,'
    "$binary" test -b CUDA0 -o MUL_MAT_ID -p '^type_a=q8_0,type_b=f32,n_mats=8,n_used=2,b=.,m=512,n=(32|33|129),k=256,'
done
