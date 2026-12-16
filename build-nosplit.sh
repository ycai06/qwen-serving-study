#!/usr/bin/env bash
# Build a private copy of the pinned server. Control and variant share one binary.
set -euo pipefail
cd "$(dirname "$0")"
src=.work/nosplit-src
rev=1579b02545274244eb159d204218d8dfab37baf0
if [[ ! -e "$src/.git" ]]; then
    git clone --branch b12977 --depth 1 https://github.com/ggml-org/llama.cpp.git "$src"
fi
patch="$PWD/patches/mmq-no-split-k.patch"
patch_sha=3979b783b8f76a350a86cb0f527a10b3fdac6e9d77369aaee3e9cea42a7cf72c
printf '%s  %s\n' "$patch_sha" "$patch" | sha256sum --check

# Compare the entire worktree against a private index. Never reset, clean or
# overwrite edits in a pre-existing checkout. A linked worktree is valid too.
(
    cd "$src"
    if [[ "$(git rev-parse HEAD)" != "$rev" ]]; then
        echo "Expected llama.cpp at $rev. Existing checkout left intact." >&2
        exit 1
    fi
    scratch=$(mktemp -d)
    trap 'rm -f -- "$scratch/index" "$scratch/index.lock" "$scratch/extras"; rmdir "$scratch"' EXIT
    export GIT_INDEX_FILE="$scratch/index"
    git read-tree "$rev"
    git ls-files --others -z > "$scratch/extras"
    if [[ -s "$scratch/extras" ]]; then
        echo "Unexpected files in $src. Move them aside before building." >&2
        exit 1
    fi
    if git diff --quiet --; then
        git apply "$patch"
    fi
    git apply --cached "$patch"
    if ! git diff --quiet --; then
        echo "Expected only mmq-no-split-k.patch in $src. Existing edits left intact." >&2
        exit 1
    fi
)
cmake -S "$src" -B .work/nosplit-build -G Ninja \
    -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120a-real}" \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build .work/nosplit-build --target llama-server test-backend-ops --parallel "${JOBS:-6}"
