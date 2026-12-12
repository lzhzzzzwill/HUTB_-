#!/bin/bash
# 离线渲染器编译（Apple Silicon, 纯 CPU, 多线程）
set -e
cd "$(dirname "$0")"
clang++ -O3 -std=c++17 -arch arm64 -pthread -march=armv8-a -ffast-math \
    src/main.cpp src/scene.cpp -o renderer -I src
echo "build -> ./renderer"
