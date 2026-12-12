#!/bin/bash
# one-time setup: three.js for authoring, python libs for post
set -e
cd "$(dirname "$0")"
python3 -m pip install --quiet --target ./.pylib opencv-python-headless imageio-ffmpeg
cd author && npm install three --no-audit --no-fund
echo "setup ok"
