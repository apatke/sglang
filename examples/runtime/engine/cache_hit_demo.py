"""
Cache Hit Demo: Demonstrates KV cache hit behavior in SGLang

This script sends prompts, waits a few seconds, then sends the same prompts again
to demonstrate that cache hits result in significantly lower latency.

Usage:
python3 cache_hit_demo.py --model meta-llama/Llama-3.1-8B-Instruct --prompt-file prompt.txt

With custom token size:
python3 cache_hit_demo.py --model meta-llama/Llama-3.1-8B-Instruct --prompt-file prompt.txt --num-tokens 2000

With custom delay between first and second request:
python3 cache_hit_demo.py --model meta-llama/Llama-3.1-8B-Instruct --prompt-file prompt.txt --delay 5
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
    if not os.path.isabs(filepath):
        sglang_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
        filepath = os.path.join(sglang_root, filepath)
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    if max_chars and len(content) > max_chars:
        content = content[:max_chars]
    
    return content


def run_single_prompt(llm, prompt: str, sampling_params: dict, label: str) -> dict:
    """Run a single prompt and return timing info."""
    start_time = time.perf_counter()
    outputs = llm.generate([prompt], sampling_params)
    end_time = time.perf_counter()
    
    total_time_ms = (end_time - start_time) * 1000
    output = outputs[0]
    meta = output.get('meta_info', {})
    
    return {
        'label': label,
        'prompt_tokens': meta.get('prompt_tokens', 0),
        'completion_tokens': meta.get('completion_tokens', 0),
        'cached_tokens': meta.get('cached_tokens', 0),
        'e2e_time_ms': total_time_ms,
        'output_text': output.get('text', '')[:100],  # First 100 chars
    }


def main(
    server_args: ServerArgs,
    prompt_file: str = None,
    num_tokens: int = 1000,
    delay_seconds: float = 3.0,
):
    # Load full prompt content
    full_prompt = load_prompt_from_file(prompt_file)
    print(f"Loaded prompt from {prompt_file}: {len(full_prompt):,} chars (~{len(full_prompt)//4:,} tokens)")
    
    # Create sampling params
    sampling_params = {"temperature": 0.8, "top_p": 0.95, "max_new_tokens": 50}

    # Create engine
    llm = sgl.Engine(**dataclasses.asdict(server_args))

    # Define test cases - each is a tuple of (token_size, description)
    # Using different token sizes to test cache behavior at various scales
    test_cases = [
        (500, "Short prompt"),
        (1000, "Medium prompt"),
        (2000, "Long prompt"),
        (1500, "Medium-long prompt"),
        (800, "Short-medium prompt"),
        (2500, "Very long prompt"),
    ]
    
    print(f"\n{'='*80}")
    print(f"CACHE HIT DEMO - Testing {len(test_cases)} prompts")
    print(f"Delay between first and second request: {delay_seconds} seconds")
    print(f"{'='*80}\n")
    
    all_results = []
    
    for i, (token_size, description) in enumerate(test_cases):
        print(f"\n{'='*80}")
        print(f"TEST {i+1}/{len(test_cases)}: {description} (~{token_size} tokens)")
        print(f"{'='*80}")
        
        # Truncate prompt to target token size (~4 chars per token)
        max_chars = token_size * 4
        prompt = full_prompt[:max_chars] if max_chars < len(full_prompt) else full_prompt
        
        # Flush cache before first request to ensure clean state
        print("\n[1] Flushing cache to ensure clean state...")
        llm.flush_cache()
        time.sleep(0.5)
        
        # First request (cache miss expected)
        print(f"[2] Sending FIRST request (cache miss expected)...")
        result1 = run_single_prompt(llm, prompt, sampling_params, "First (cache miss)")
        print(f"    ✓ Completed in {result1['e2e_time_ms']:.2f} ms")
        print(f"    Prompt tokens: {result1['prompt_tokens']}, Cached tokens: {result1['cached_tokens']}")
        
        # Wait before second request
        print(f"\n[3] Waiting {delay_seconds} seconds before second request...")
        time.sleep(delay_seconds)
        
        # Second request (cache hit expected)
        print(f"[4] Sending SECOND request (cache HIT expected)...")
        result2 = run_single_prompt(llm, prompt, sampling_params, "Second (cache hit)")
        print(f"    ✓ Completed in {result2['e2e_time_ms']:.2f} ms")
        print(f"    Prompt tokens: {result2['prompt_tokens']}, Cached tokens: {result2['cached_tokens']}")
        
        # Calculate speedup
        speedup = result1['e2e_time_ms'] / result2['e2e_time_ms'] if result2['e2e_time_ms'] > 0 else 0
        time_saved_ms = result1['e2e_time_ms'] - result2['e2e_time_ms']
        
        print(f"\n[RESULT] Speedup: {speedup:.2f}x ({time_saved_ms:.2f} ms saved)")
        
        all_results.append({
            'test_num': i + 1,
            'description': description,
            'token_size': token_size,
            'first_time_ms': result1['e2e_time_ms'],
            'second_time_ms': result2['e2e_time_ms'],
            'first_cached': result1['cached_tokens'],
            'second_cached': result2['cached_tokens'],
            'speedup': speedup,
            'time_saved_ms': time_saved_ms,
        })
    
    # Print summary table
    print(f"\n\n{'='*100}")
    print("CACHE HIT DEMO - SUMMARY")
    print(f"{'='*100}")
    print(f"{'#':<4} {'Description':<22} {'Tokens':<8} {'1st (ms)':<12} {'2nd (ms)':<12} {'Saved (ms)':<12} {'Speedup':<10}")
    print("-" * 100)
    
    for r in all_results:
        print(f"{r['test_num']:<4} {r['description']:<22} {r['token_size']:<8} "
              f"{r['first_time_ms']:<12.2f} {r['second_time_ms']:<12.2f} "
              f"{r['time_saved_ms']:<12.2f} {r['speedup']:<10.2f}x")
    
    print("-" * 100)
    
    # Overall stats
    avg_speedup = sum(r['speedup'] for r in all_results) / len(all_results)
    avg_time_saved = sum(r['time_saved_ms'] for r in all_results) / len(all_results)
    total_time_saved = sum(r['time_saved_ms'] for r in all_results)
    
    print(f"\nAverage speedup: {avg_speedup:.2f}x")
    print(f"Average time saved per request: {avg_time_saved:.2f} ms")
    print(f"Total time saved across all tests: {total_time_saved:.2f} ms")
    print(f"{'='*100}")
    
    # Verify cache hits
    cache_hit_count = sum(1 for r in all_results if r['second_cached'] > 0 or r['speedup'] > 1.5)
    print(f"\nCache hit verification: {cache_hit_count}/{len(all_results)} tests showed cache benefit")
    
    if cache_hit_count < len(all_results):
        print("⚠️  Some tests may not have shown cache hits - this could indicate:")
        print("   - Cache capacity issues")
        print("   - Cache eviction between requests")
        print("   - Prompt tokens below minimum cache threshold")
    else:
        print("✓ All tests showed cache hit benefits!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo script to demonstrate KV cache hit behavior")
    ServerArgs.add_cli_args(parser)
    
    parser.add_argument("--prompt-file", type=str, default="prompt.txt",
                        help="Path to a text file containing the prompt")
    parser.add_argument("--num-tokens", type=int, default=1000,
                        help="Number of tokens for single prompt mode (not used in multi-prompt mode)")
    parser.add_argument("--delay", type=float, default=3.0,
                        help="Delay in seconds between first and second request (default: 3.0)")
    
    args = parser.parse_args()
    server_args = ServerArgs.from_cli_args(args)
    main(
        server_args,
        prompt_file=args.prompt_file,
        num_tokens=args.num_tokens,
        delay_seconds=args.delay,
    )
