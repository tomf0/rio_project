#!/usr/bin/env bash
# Run once on a fresh pod:  bash setup.sh
set -e
cd "$(dirname "$0")"
pip install -q -r requirements.txt
# Hugging Face cache stays in its default place on the container disk (~/.cache/huggingface).
# HF_TOKEN must be set as a pod environment variable (needed for Gemma, which is gated)
if [ -z "${HF_TOKEN:-}" ]; then echo "WARNING: HF_TOKEN is not set; the gated Llama and Gemma models will fail to download"; fi
python -c "import torch, transformers, wtpsplit; print('torch', torch.__version__, '| transformers', transformers.__version__, '| GPU', torch.cuda.get_device_name(0))"
