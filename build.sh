#!/usr/bin/env bash
# build.sh — Convenience script for Daedalus
set -euo pipefail

BUILD_TYPE=${1:-Debug}
BUILD_DIR="build"

echo "=== Daedalus build ($BUILD_TYPE) ==="

cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DDAEDALUS_BUILD_TESTS=ON \
  -DDAEDALUS_BUILD_EXAMPLES=ON \
  -DDAEDALUS_BUILD_TOOLS=ON \
  -DDAEDALUS_ENABLE_SIMD=ON \
  -DDAEDALUS_ENABLE_OPENMP=ON \
  "$@"

cmake --build "$BUILD_DIR" --parallel "$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

echo ""
echo "=== Running tests ==="
ctest --test-dir "$BUILD_DIR" --output-on-failure --parallel 4
echo ""
echo "Build artefacts:"
ls -lh "$BUILD_DIR/bin/" 2>/dev/null || true
ls -lh "$BUILD_DIR/lib/" 2>/dev/null || true
