#!/bin/bash
# Run the instrumented HiCache demo script
#
# This script runs the cache demo with HiCache instrumentation to track
# whether the hierarchical caching system is being called.
#
# Usage:
#   ./run_hicache_instrumented_demo.sh
#   ./run_hicache_instrumented_demo.sh --hicache-storage-backend file  # With storage backend
#

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment
source /home/ubuntu/apatke/sglang_env/bin/activate

# Set HuggingFace cache
export HF_HOME=/home/ubuntu/apatke/.cache/huggingface

# Create temp directory for hicache file storage backend if using it
export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/tmp/hicache_demo_storage
mkdir -p "$SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"

echo "=========================================="
echo "HiCache Instrumented Demo"
echo "=========================================="
echo ""
echo "This script runs the cache demo with HiCache enabled and instrumented"
echo "to verify that the hierarchical caching system is being called."
echo ""
echo "Storage directory: $SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"
echo ""

# Run the instrumented demo with HiCache enabled
# Key arguments:
#   --enable-hierarchical-cache: Enable the HiCache system
#   --hicache-ratio 2.0: Host memory is 2x the GPU memory size
#   --hicache-write-policy write_through: Write to host immediately on cache hit
#
python examples/runtime/engine/cache_hit_demo_instrumented.py \
    --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
    --enable-hierarchical-cache \
    --hicache-ratio 2.0 \
    --hicache-write-policy write_through \
    --enable-metrics \
    --prompt-file prompt.txt \
    --delay 3 \
    "$@"

echo ""
echo "Demo complete. Check the output above for HiCache activity reports."
