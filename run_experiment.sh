#!/bin/bash
# Main experimentation loop for sglang

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
source /home/ubuntu/apatke/sglang_env/bin/activate
export HF_HOME=/home/ubuntu/apatke/.cache/huggingface

python examples/runtime/engine/offline_batch_inference.py --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --enable-metrics --prompt-file prompt.txt --token-sizes 1000,2000,4000,8000 "$@"

