#!/bin/sh
# cuda/build.sh <name> [extra nvcc args]   cuda/<name>.cu -> cuda/lib/libdd_<name>.so    ARCHS="80 86 89 120" for a release build
set -e
cd "$(dirname "$0")"
name=$1; shift
GEN=""; for a in ${ARCHS:-86}; do GEN="$GEN -gencode arch=compute_$a,code=sm_$a"; done
mkdir -p lib
${NVCC:-/opt/cuda/bin/nvcc} -O3 -std=c++17 -Xcompiler -fPIC -Xcompiler -fvisibility=hidden -allow-unsupported-compiler $GEN "$@" -shared "$name.cu" -o "lib/libdd_$name.tmp.so" -cudart static
mv "lib/libdd_$name.tmp.so" "lib/libdd_$name.so"
echo "built cuda/lib/libdd_$name.so"
