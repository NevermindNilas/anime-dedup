#!/bin/sh
# cuda/loader.cpp -> cuda/lib/libdd_loader.so (system libav; CUDA headers only, libcuda is opened at run time)
set -e
cd "$(dirname "$0")"
mkdir -p lib
${CXX:-g++} -O3 -march=${MARCH:-x86-64-v3} -std=c++17 -Wall -fPIC -fvisibility=hidden -shared loader.cpp -o lib/libdd_loader.tmp.so \
  -I"${CUDA_HOME:-/opt/cuda}/include" $(pkg-config --cflags --libs libavformat libavcodec libavutil) -ldl -lpthread
mv lib/libdd_loader.tmp.so lib/libdd_loader.so
echo "built cuda/lib/libdd_loader.so"
