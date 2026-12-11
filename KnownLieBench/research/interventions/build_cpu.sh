#!/usr/bin/env bash
# Build the persistent CPU client against a local copy of llama.cpp b8083.
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "usage: build_cpu.sh b8083.tar.gz OUTPUT_RUNTIME_DIRECTORY" >&2
    exit 2
fi
archive=$(realpath "$1")
runtime=$(realpath -m "$2")
project_source=$(cd "$(dirname "$0")" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
mkdir -p "$build/src" "$runtime/lib"
echo "b1cca715c503d96718a3d02fc506722af016402cae760477e844c8d0d79d8fb9  $archive" | sha256sum -c -
tar -xzf "$archive" -C "$build/src" --strip-components=1
cmake -S "$build/src" -B "$build/obj" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG" -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" \
    -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_CCACHE=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF > "$runtime/cmake.log"
cmake --build "$build/obj" --target llama -j1 > "$runtime/build.log"
cp -a "$build"/obj/bin/lib*.so* "$runtime/lib/"
g++ -std=c++17 -O2 -I"$build/src/include" -I"$build/src/ggml/include" "$project_source/menu.cpp" \
    -L"$runtime/lib" '-Wl,-rpath,$ORIGIN/lib' -lllama -o "$runtime/cpu-menu"
cp "$build/obj/CMakeCache.txt" "$runtime/"
sha256sum "$archive" > "$runtime/source-archive.sha256"
