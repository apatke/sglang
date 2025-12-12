#!/bin/bash
# Run the instrumented HiCache demo script
#
# This script runs the cache demo with HiCache instrumentation to track
# whether the hierarchical caching system is being called.
#
# Usage:
#   ./run_hicache_instrumented_demo.sh
#   ./run_hicache_instrumented_demo.sh --storage   # With storage backend
#   ./run_hicache_instrumented_demo.sh --disk-only # Test loading from disk
#

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment
source /home/ubuntu/apatke/sglang_env/bin/activate

# Set HuggingFace cache
export HF_HOME=/home/ubuntu/apatke/.cache/huggingface

echo "=========================================="
echo "HiCache Instrumented Demo"
echo "=========================================="
echo ""

# Run the instrumented demo
# Default settings (applied automatically by the Python script):
#   --enable-hierarchical-cache
#   --hicache-ratio 2.0
#   --hicache-write-policy write_through
#   --enable-metrics
#
python run_hicache_instrumented_demo.py \
    --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
    --prompt-file prompt.txt \
    --delay 3 \
    "$@"

echo ""
echo "Demo complete. Check the output above for HiCache activity reports."
