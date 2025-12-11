"""
HiCache Instrumented Demo: Tracks and reports all HiCache system calls

This script extends the cache demo to instrument and monitor the hierarchical
caching (HiCache) system to verify whether it's being called and how.

The instrumentation is applied via monkey-patching before importing sglang,
and uses file-based logging to track calls across processes.

Usage:
python3 cache_hit_demo_instrumented.py --model meta-llama/Llama-3.1-8B-Instruct \
    --enable-hierarchical-cache --prompt-file prompt.txt

With storage backend:
python3 cache_hit_demo_instrumented.py --model meta-llama/Llama-3.1-8B-Instruct \
    --enable-hierarchical-cache --hicache-storage-backend file --prompt-file prompt.txt
"""

import argparse
import atexit
import dataclasses
import json
import os
import sys
import tempfile
import threading
import time
from collections import defaultdict
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# =============================================================================
# Cross-Process HiCache Instrumentation Framework
# Must be set up BEFORE importing sglang to affect subprocess initialization
# =============================================================================

# Global instrumentation log file
INSTRUMENTATION_LOG_FILE = os.environ.get(
    'HICACHE_INSTRUMENTATION_LOG', 
    '/tmp/hicache_instrumentation.jsonl'
)

def _log_hicache_call(method_name: str, args_info: dict = None, 
                      duration_ms: float = None, data_size: int = None,
                      process_type: str = "unknown"):
    """Log a HiCache call to the shared log file."""
    try:
        entry = {
            'timestamp': time.time(),
            'method': method_name,
            'process': process_type,
            'pid': os.getpid(),
            'duration_ms': duration_ms,
            'data_size': data_size,
        }
        if args_info:
            entry['args'] = args_info
        
        with open(INSTRUMENTATION_LOG_FILE, 'a') as f:
            f.write(json.dumps(entry) + '\n')
    except Exception as e:
        pass  # Silent fail to avoid disrupting normal operation


def _create_cross_process_wrapper(original_method: Callable, class_name: str, 
                                   method_name: str, process_type: str = "scheduler"):
    """Create a wrapper that logs calls to a shared file."""
    full_name = f"{class_name}.{method_name}"
    
    @wraps(original_method)
    def wrapper(self, *args, **kwargs):
        start_time = time.perf_counter()
        
        # Extract data size info
        data_size = None
        try:
            import torch
            for arg in args[:3]:  # Check first few args
                if isinstance(arg, torch.Tensor):
                    data_size = arg.numel()
                    break
        except:
            pass
        
        try:
            result = original_method(self, *args, **kwargs)
            return result
        finally:
            duration_ms = (time.perf_counter() - start_time) * 1000
            _log_hicache_call(full_name, None, duration_ms, data_size, process_type)
    
    return wrapper


def install_cross_process_instrumentation():
    """
    Install instrumentation that will be inherited by child processes.
    This modifies the actual class methods so child processes inherit them.
    """
    # Clear the log file
    try:
        open(INSTRUMENTATION_LOG_FILE, 'w').close()
    except:
        pass
    
    # We need to patch after the modules are imported but before instances are created
    # This is done via an import hook
    original_import = __builtins__.__import__ if hasattr(__builtins__, '__import__') else __import__
    
    patched_classes = set()
    
    def patching_import(name, *args, **kwargs):
        module = original_import(name, *args, **kwargs)
        
        # Patch HiCache classes when they're imported
        if 'cache_controller' in name and 'HiCacheController' not in patched_classes:
            try:
                from sglang.srt.managers.cache_controller import HiCacheController
                controller_methods = [
                    'write', 'load', 'start_writing', 'start_loading',
                    'evict_device', 'evict_host', 'prefetch', 'write_storage',
                ]
                for method_name in controller_methods:
                    if hasattr(HiCacheController, method_name):
                        original = getattr(HiCacheController, method_name)
                        if callable(original) and not isinstance(original, property):
                            wrapped = _create_cross_process_wrapper(
                                original, "HiCacheController", method_name, "scheduler"
                            )
                            setattr(HiCacheController, method_name, wrapped)
                patched_classes.add('HiCacheController')
                print(f"[HiCache Instrumentation] Patched HiCacheController in process {os.getpid()}")
            except Exception as e:
                pass
        
        if 'hiradix_cache' in name and 'HiRadixCache' not in patched_classes:
            try:
                from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
                cache_methods = [
                    'write_backup', 'write_backup_storage', 'load_back', 'init_load_back',
                    'evict', 'evict_host', 'check_hicache_events', 'prefetch_from_storage',
                    'match_prefix', 'insert',
                ]
                for method_name in cache_methods:
                    if hasattr(HiRadixCache, method_name):
                        original = getattr(HiRadixCache, method_name)
                        if callable(original) and not isinstance(original, property):
                            wrapped = _create_cross_process_wrapper(
                                original, "HiRadixCache", method_name, "scheduler"
                            )
                            setattr(HiRadixCache, method_name, wrapped)
                patched_classes.add('HiRadixCache')
                print(f"[HiCache Instrumentation] Patched HiRadixCache in process {os.getpid()}")
            except Exception as e:
                pass
        
        return module
    
    # Install the patching import hook
    import builtins
    builtins.__import__ = patching_import
    
    return INSTRUMENTATION_LOG_FILE


def read_instrumentation_log() -> Dict[str, Any]:
    """Read and aggregate the instrumentation log."""
    stats = defaultdict(lambda: {
        'call_count': 0,
        'total_time_ms': 0.0,
        'min_time_ms': float('inf'),
        'max_time_ms': 0.0,
        'total_data_size': 0,
        'calls': []
    })
    
    try:
        with open(INSTRUMENTATION_LOG_FILE, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    method = entry.get('method', 'unknown')
                    duration = entry.get('duration_ms', 0)
                    data_size = entry.get('data_size', 0) or 0
                    
                    stats[method]['call_count'] += 1
                    stats[method]['total_time_ms'] += duration
                    stats[method]['min_time_ms'] = min(stats[method]['min_time_ms'], duration)
                    stats[method]['max_time_ms'] = max(stats[method]['max_time_ms'], duration)
                    stats[method]['total_data_size'] += data_size
                    if len(stats[method]['calls']) < 20:  # Keep last 20 calls
                        stats[method]['calls'].append(entry)
                except:
                    continue
    except FileNotFoundError:
        pass
    
    # Calculate averages
    for method, data in stats.items():
        if data['call_count'] > 0:
            data['avg_time_ms'] = data['total_time_ms'] / data['call_count']
            if data['total_data_size'] > 0:
                data['avg_data_size'] = data['total_data_size'] / data['call_count']
        if data['min_time_ms'] == float('inf'):
            data['min_time_ms'] = 0
    
    return dict(stats)


def print_instrumentation_report(header: str = "HiCache Instrumentation Report"):
    """Print a formatted report of the instrumentation data."""
    stats = read_instrumentation_log()
    
    print(f"\n{'='*80}")
    print(f"{header}")
    print(f"{'='*80}")
    
    if not stats:
        print("⚠️  No HiCache calls were recorded!")
        print("   This likely means hierarchical caching is not enabled.")
        print("   Make sure to use --enable-hierarchical-cache flag.")
        print(f"{'='*80}\n")
        return
    
    # Group by component
    controller_methods = [k for k in stats.keys() if 'Controller' in k]
    cache_methods = [k for k in stats.keys() if 'Cache' in k and 'Controller' not in k]
    
    def print_method_stats(methods: List[str], section_name: str):
        if not methods:
            return
        print(f"\n{section_name}:")
        print("-" * 70)
        print(f"{'Method':<45} {'Calls':<10} {'Avg(ms)':<12} {'Total(ms)':<12}")
        print("-" * 70)
        for method in sorted(methods):
            s = stats[method]
            print(f"{method:<45} {s['call_count']:<10} {s.get('avg_time_ms', 0):.3f}{'':>5} {s['total_time_ms']:.2f}")
            if s['total_data_size'] > 0:
                print(f"  └─ Data: {s['total_data_size']:,} tokens total")
    
    print_method_stats(controller_methods, "📦 HiCacheController Methods")
    print_method_stats(cache_methods, "🌲 HiRadixCache Methods")
    
    # Summary
    total_calls = sum(s['call_count'] for s in stats.values())
    print(f"\n{'='*80}")
    print(f"SUMMARY: {total_calls} total HiCache-related calls across all processes")
    
    # Key indicators
    write_calls = stats.get('HiCacheController.write', {}).get('call_count', 0)
    load_calls = stats.get('HiCacheController.load', {}).get('call_count', 0)
    backup_calls = stats.get('HiRadixCache.write_backup', {}).get('call_count', 0)
    load_back_calls = stats.get('HiRadixCache.load_back', {}).get('call_count', 0)
    match_calls = stats.get('HiRadixCache.match_prefix', {}).get('call_count', 0)
    insert_calls = stats.get('HiRadixCache.insert', {}).get('call_count', 0)
    check_calls = stats.get('HiRadixCache.check_hicache_events', {}).get('call_count', 0)
    
    print(f"\nKey Operations:")
    print(f"  • Cache match_prefix calls: {match_calls}")
    print(f"  • Cache insert calls: {insert_calls}")
    print(f"  • Device → Host writes: {write_calls}")
    print(f"  • Host → Device loads: {load_calls}")
    print(f"  • Cache backup triggers: {backup_calls}")
    print(f"  • Cache load-back triggers: {load_back_calls}")
    print(f"  • HiCache event checks: {check_calls}")
    
    if match_calls > 0 or insert_calls > 0 or check_calls > 0:
        print(f"\n✅ HiCache system is ACTIVE and being used!")
        if write_calls > 0:
            print(f"   ✓ KV cache is being backed up to host memory")
        if load_calls > 0:
            print(f"   ✓ KV cache is being loaded from host memory")
    else:
        print(f"\n⚠️  HiCache system may not be fully utilized.")
        print(f"   (No core operations detected)")
    
    print(f"{'='*80}\n")


# =============================================================================
# Alternative: Direct Module Patching Approach
# This patches the modules immediately after they are imported
# =============================================================================

def apply_direct_patches():
    """
    Apply patches directly to HiCache modules.
    Call this after imports but before engine creation.
    """
    try:
        from sglang.srt.managers.cache_controller import HiCacheController
        from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
        
        # Patch HiCacheController
        controller_methods = [
            'write', 'load', 'start_writing', 'start_loading',
            'evict_device', 'evict_host', 'prefetch', 'write_storage',
        ]
        for method_name in controller_methods:
            if hasattr(HiCacheController, method_name):
                original = getattr(HiCacheController, method_name)
                if callable(original) and not isinstance(original, property) and not hasattr(original, '_instrumented'):
                    wrapped = _create_cross_process_wrapper(
                        original, "HiCacheController", method_name, "scheduler"
                    )
                    wrapped._instrumented = True
                    setattr(HiCacheController, method_name, wrapped)
        
        # Patch HiRadixCache
        cache_methods = [
            'write_backup', 'write_backup_storage', 'load_back', 'init_load_back',
            'evict', 'evict_host', 'check_hicache_events', 'prefetch_from_storage',
            'match_prefix', 'insert',
        ]
        for method_name in cache_methods:
            if hasattr(HiRadixCache, method_name):
                original = getattr(HiRadixCache, method_name)
                if callable(original) and not isinstance(original, property) and not hasattr(original, '_instrumented'):
                    wrapped = _create_cross_process_wrapper(
                        original, "HiRadixCache", method_name, "scheduler"
                    )
                    wrapped._instrumented = True
                    setattr(HiRadixCache, method_name, wrapped)
        
        print("✅ HiCache instrumentation applied to modules!")
        return True
    except ImportError as e:
        print(f"⚠️  Could not import HiCache modules: {e}")
        return False


# =============================================================================
# Clear instrumentation log
# =============================================================================
try:
    open(INSTRUMENTATION_LOG_FILE, 'w').close()
    print(f"📝 Instrumentation log: {INSTRUMENTATION_LOG_FILE}")
except:
    pass


# Now import sglang (patches will be applied via the init script if present)
import torch

import sglang as sgl
from sglang.srt.server_args import ServerArgs

# Apply patches after import
apply_direct_patches()


# =============================================================================
# Demo Script Logic
# =============================================================================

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
        'output_text': output.get('text', '')[:100],
    }


def main(
    server_args: ServerArgs,
    prompt_file: str = None,
    num_tokens: int = 1000,
    delay_seconds: float = 3.0,
):
    # Verify hierarchical cache is enabled
    if not server_args.enable_hierarchical_cache:
        print("\n" + "="*80)
        print("⚠️  WARNING: Hierarchical cache is NOT enabled!")
        print("   Add --enable-hierarchical-cache to enable HiCache.")
        print("   Running anyway to show baseline behavior...")
        print("="*80 + "\n")
    else:
        print("\n" + "="*80)
        print("✅ Hierarchical cache (HiCache) is ENABLED")
        print(f"   HiCache ratio: {server_args.hicache_ratio}")
        print(f"   HiCache size: {server_args.hicache_size} GB")
        print(f"   Write policy: {server_args.hicache_write_policy}")
        print(f"   IO backend: {server_args.hicache_io_backend}")
        print(f"   Storage backend: {server_args.hicache_storage_backend or 'None'}")
        print("="*80 + "\n")
    
    # Load full prompt content
    full_prompt = load_prompt_from_file(prompt_file)
    print(f"Loaded prompt from {prompt_file}: {len(full_prompt):,} chars (~{len(full_prompt)//4:,} tokens)")
    
    # Create sampling params
    sampling_params = {"temperature": 0.8, "top_p": 0.95, "max_new_tokens": 50}

    # Create engine
    print("\nInitializing SGLang Engine...")
    llm = sgl.Engine(**dataclasses.asdict(server_args))
    print("Engine initialized!\n")
    
    # Wait a moment for scheduler to initialize with HiCache
    time.sleep(1)

    # Test cases
    test_cases = [
        (500, "Short prompt"),
        (1000, "Medium prompt"),
        (2000, "Long prompt"),
        (1500, "Medium-long prompt"),
        (800, "Short-medium prompt"),
        (2500, "Very long prompt"),
    ]
    
    print(f"{'='*80}")
    print(f"INSTRUMENTED HICACHE DEMO - Testing {len(test_cases)} prompts")
    print(f"Delay between first and second request: {delay_seconds} seconds")
    print(f"{'='*80}\n")
    
    all_results = []
    
    for i, (token_size, description) in enumerate(test_cases):
        print(f"\n{'='*80}")
        print(f"TEST {i+1}/{len(test_cases)}: {description} (~{token_size} tokens)")
        print(f"{'='*80}")
        
        # Truncate prompt
        max_chars = token_size * 4
        prompt = full_prompt[:max_chars] if max_chars < len(full_prompt) else full_prompt
        
        # Flush cache
        print("\n[1] Flushing cache to ensure clean state...")
        llm.flush_cache()
        time.sleep(0.5)
        
        # First request (cache miss)
        print(f"[2] Sending FIRST request (cache miss expected)...")
        result1 = run_single_prompt(llm, prompt, sampling_params, "First (cache miss)")
        print(f"    ✓ Completed in {result1['e2e_time_ms']:.2f} ms")
        print(f"    Prompt tokens: {result1['prompt_tokens']}, Cached tokens: {result1['cached_tokens']}")
        
        # Check intermediate stats
        stats_after_first = read_instrumentation_log()
        if stats_after_first:
            key_methods = ['HiRadixCache.insert', 'HiRadixCache.match_prefix', 
                          'HiRadixCache.write_backup', 'HiCacheController.write']
            active_methods = [m for m in key_methods if stats_after_first.get(m, {}).get('call_count', 0) > 0]
            if active_methods:
                print(f"\n    📊 HiCache activity after first request:")
                for method in active_methods:
                    print(f"       • {method}: {stats_after_first[method]['call_count']} calls")
        
        # Wait
        print(f"\n[3] Waiting {delay_seconds} seconds before second request...")
        time.sleep(delay_seconds)
        
        # Second request (cache hit)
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
    
    # Print final HiCache report
    print_instrumentation_report("FINAL HICACHE INSTRUMENTATION REPORT")
    
    # Also print raw log content if there's data
    final_stats = read_instrumentation_log()
    if final_stats:
        print("\n📋 Sample of logged calls:")
        for method, data in list(final_stats.items())[:5]:
            print(f"   {method}: {data['call_count']} calls")
    
    # Verify cache hits
    cache_hit_count = sum(1 for r in all_results if r['second_cached'] > 0 or r['speedup'] > 1.5)
    print(f"\nCache hit verification: {cache_hit_count}/{len(all_results)} tests showed cache benefit")
    
    if cache_hit_count < len(all_results):
        print("⚠️  Some tests may not have shown cache hits")
    else:
        print("✓ All tests showed cache hit benefits!")
    
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Instrumented demo script to verify HiCache system activity")
    ServerArgs.add_cli_args(parser)
    
    parser.add_argument("--prompt-file", type=str, default="prompt.txt",
                        help="Path to a text file containing the prompt")
    parser.add_argument("--num-tokens", type=int, default=1000,
                        help="Number of tokens for single prompt mode")
    parser.add_argument("--delay", type=float, default=3.0,
                        help="Delay in seconds between first and second request")
    
    args = parser.parse_args()
    server_args = ServerArgs.from_cli_args(args)
    main(
        server_args,
        prompt_file=args.prompt_file,
        num_tokens=args.num_tokens,
        delay_seconds=args.delay,
    )
