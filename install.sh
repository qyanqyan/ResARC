#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"
python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt packaging ninja wheel psutil
python -m pip install flash-attn==2.7.2.post1 --no-build-isolation
