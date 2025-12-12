"""
Usage:
python3 offline_batch_inference.py --model meta-llama/Llama-3.1-8B-Instruct

With long prompt from file:
python3 offline_batch_inference.py --model meta-llama/Llama-3.1-8B-Instruct --prompt-file prompt.txt --max-tokens 10000

With increasing token sizes (flushes cache between each):
python3 offline_batch_inference.py --model meta-llama/Llama-3.1-8B-Instruct --prompt-file prompt.txt --token-sizes 1000,2000,4000,8000
"""

import argparse
import dataclasses
import os
import time

import sglang as sgl
from sglang.srt.server_args import ServerArgs


def load_prompt_from_file(filepath: str, max_chars: int = None) -> str:
    """Load prompt from a text file, optionally truncating to max_chars."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Check if filepath is absolute, if not make it relative to script dir's parent (sglang root)
    if not os.path.isabs(filepath):
        # Try relative to sglang root first
        sglang_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
        filepath = os.path.join(sglang_root, filepath)
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    if max_chars and len(content) > max_chars:
        content = content[:max_chars]
    
    return content


def main(
    server_args: ServerArgs,
    prompt_file: str = None,
    max_tokens: int = None,
    token_sizes: str = None,
):
    # Load full prompt content
    full_prompt = load_prompt_from_file(prompt_file)
    print(f"Loaded prompt from {prompt_file}: {len(full_prompt):,} chars (~{len(full_prompt)//4:,} tokens)")
    
    # Create sampling params
    sampling_params = {"temperature": 0.8, "top_p": 0.95, "max_new_tokens": 50}

    # Create engine
    llm = sgl.Engine(**dataclasses.asdict(server_args))

    # Determine token sizes to test
    if token_sizes:
        sizes = [int(s.strip()) for s in token_sizes.split(',')]
    elif max_tokens:
        sizes = [max_tokens]
    else:
        sizes = [1000]  # Default
    
    print(f"\n{'='*60}")
    print(f"TTFT Benchmark - Testing {len(sizes)} token size(s)")
    print(f"Token sizes: {sizes}")
    print(f"{'='*60}\n")
    
    results = []
    
    for i, num_tokens in enumerate(sizes):
        # Truncate prompt to target token size (~4 chars per token)
        max_chars = num_tokens * 4
        prompt = full_prompt[:max_chars] if max_chars < len(full_prompt) else full_prompt
        
        print(f"\n--- Test {i+1}/{len(sizes)}: ~{num_tokens} tokens ---")
        
        # Flush cache before each run to ensure no cache hits
        print("  [DEBUG MAIN] About to call llm.flush_cache()...")
        llm.flush_cache()
        print("  [DEBUG MAIN] flush_cache() returned!")
        time.sleep(0.5)  # Brief pause after flush
        print("  [DEBUG MAIN] Sleep done, about to call llm.generate()...")
        
        # Run inference
        start_time = time.perf_counter()
        outputs = llm.generate([prompt], sampling_params)
        print("  [DEBUG MAIN] generate() returned!")
        end_time = time.perf_counter()
        
        total_time_ms = (end_time - start_time) * 1000
        
        # Extract results
        output = outputs[0]
        meta = output.get('meta_info', {})
        actual_tokens = meta.get('prompt_tokens', num_tokens)
        
        results.append({
            'target_tokens': num_tokens,
            'actual_tokens': actual_tokens,
            'e2e_time_ms': total_time_ms,
        })
        
        print(f"  Prompt tokens: {actual_tokens}")
        print(f"  E2E time: {total_time_ms:.2f} ms")
    
    # Print summary table
    print(f"\n{'='*60}")
    print("TTFT Benchmark Results")
    print(f"{'='*60}")
    print(f"{'Tokens':<12} {'E2E (ms)':<15}")
    print("-" * 30)
    for r in results:
        print(f"{r['actual_tokens']:<12} {r['e2e_time_ms']:<15.2f}")
    print(f"{'='*60}")


# The __main__ condition is necessary here because we use "spawn" to create subprocesses
# Spawn starts a fresh program every time, if there is no __main__, it will run into infinite loop to keep spawning processes from sgl.Engine
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    
    # Custom arguments for this script
    parser.add_argument("--prompt-file", type=str, default="prompt.txt",
                        help="Path to a text file containing the prompt (e.g., prompt.txt)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Maximum number of tokens to use from the prompt file (single run)")
    parser.add_argument("--token-sizes", type=str, default=None,
                        help="Comma-separated list of token sizes to test (e.g., 1000,2000,4000,8000)")
    
    args = parser.parse_args()
    server_args = ServerArgs.from_cli_args(args)
    main(
        server_args,
        prompt_file=args.prompt_file,
        max_tokens=args.max_tokens,
        token_sizes=args.token_sizes,
    )
