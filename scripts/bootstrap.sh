#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null
command -v ffmpeg >/dev/null
uv venv --system-site-packages .venv
uv pip install --python .venv/bin/python 'torch==2.8.0' 'torchvision==0.23.0' 'numpy<2' 'opencv-python-headless<4.12' scipy pillow pydantic PyYAML requests huggingface_hub einops safetensors timm ftfy==6.1.1 iopath pycocotools psutil regex decord 'setuptools<81'
mkdir -p vendor models artifacts
if [ ! -d vendor/sam3/.git ]; then git clone https://github.com/facebookresearch/sam3.git vendor/sam3; fi
if [ ! -d vendor/vggt-omega/.git ]; then git clone https://github.com/facebookresearch/vggt-omega.git vendor/vggt-omega; fi
if [ -f src/everworld/resources/configs/model_revisions.json ]; then
  .venv/bin/python scripts/pin_revisions.py
fi
uv pip install --python .venv/bin/python --no-deps -e vendor/sam3 -e vendor/vggt-omega -e .
.venv/bin/python scripts/download_models.py
.venv/bin/everworld doctor
