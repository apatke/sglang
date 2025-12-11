#!/bin/bash
# Run the cache hit demo script

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
source /home/ubuntu/apatke/sglang_env/bin/activate
export HF_HOME=/home/ubuntu/apatke/.cache/huggingface

python examples/runtime/engine/cache_hit_demo.py --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --enable-metrics --prompt-file prompt.txt --delay 3 "$@"
