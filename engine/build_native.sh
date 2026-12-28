#!/usr/bin/env bash
# Build the native engine CLI (golden generation / parity testing).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p engine/build
CXX="${CXX:-$(command -v clang++ || echo g++)}"
if [[ -f splat/itwom3.0.cpp ]]; then
  "$CXX" -O2 -std=gnu++11 -pthread -w \
    -o engine/build/splat_cli \
    engine/driver.cpp engine/native/main.cpp splat/itwom3.0.cpp
  echo "built engine/build/splat_cli"
else
  echo "skipped engine/build/splat_cli: splat/itwom3.0.cpp not found"
fi
"$CXX" -O2 -std=gnu++11 -pthread -w \
  -o engine/build/ultra_cli \
  engine/native/ultra_main.cpp engine/native/itwom_threadsafe.cpp
echo "built engine/build/ultra_cli"
OPENCL="-lOpenCL"; HEADER="CL/cl.h"
if [[ "$(uname -s)" == "Darwin" ]]; then OPENCL="-framework OpenCL"; HEADER="OpenCL/opencl.h"; fi
if echo "#include <$HEADER>" | "$CXX" -E -x c++ - >/dev/null 2>&1; then
  "$CXX" -O2 -std=gnu++11 -w \
    -o engine/build/ultra_cli_opencl \
    engine/opencl/ultra_cli_opencl.cpp $OPENCL
  echo "built engine/build/ultra_cli_opencl"
else
  echo "skipped engine/build/ultra_cli_opencl: OpenCL headers not found (ocl-icd-opencl-dev)"
fi
