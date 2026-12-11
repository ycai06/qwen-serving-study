#!/usr/bin/env bash
# Build a private copy of the pinned server. Control and variant share one binary.
set -euo pipefail
cd "$(dirname "$0")"
src=.work/llama.cpp
rev=1579b02545274244eb159d204218d8dfab37baf0
if [[ ! -d "$src/.git" ]]; then
    git clone --branch b12977 --depth 1 https://github.com/ggml-org/llama.cpp.git "$src"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || exit 1
patch="$PWD/patches/short-tail.patch"
if ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$src" apply "$patch"
fi
cmake -S "$src" -B .work/build -G Ninja \
    -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120a-real}" \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build .work/build --target llama-server --parallel "${JOBS:-6}"
