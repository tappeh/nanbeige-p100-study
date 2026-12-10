#!/usr/bin/env bash
set -euo pipefail

# Build Kmic-68/llama.cpp (p100-moe branch) for Tesla P100 (sm_60)
# with all 9 FlashAttention KV cache pairs compiled in.

REPO_DIR="${1:-./llama.cpp-p100-moe}"
BUILD_DIR="${2:-./build-p100-fa}"
COMMIT="${COMMIT:-a85436b498309ffc01f0ec0c1e64ee96c890ddc7}"
JOBS="${JOBS:-$(nproc)}"

if [ ! -d "$REPO_DIR/.git" ]; then
  git clone --branch p100-moe https://github.com/Kmic-68/llama.cpp "$REPO_DIR"
fi

if [ -n "$COMMIT" ]; then
  git -C "$REPO_DIR" checkout "$COMMIT"
fi

cmake -S "$REPO_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;q8_0-q5_1;q5_1-q5_1;q8_0-q4_0;q5_0-q5_0;q5_0-q4_0" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "$BUILD_DIR" \
  --target llama-server llama-bench llama-perplexity \
  -j "$JOBS"

echo "Built binaries in $BUILD_DIR/bin/"
