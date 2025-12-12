#!/usr/bin/env python3
"""
HiCache Instrumented Demo

A single script that runs the cache hit demo with HiCache method instrumentation.
Instruments HiRadixCache, HiCacheController, and HiCacheFile classes to log all calls.

Usage:
    python run_hicache_instrumented_demo.py
    python run_hicache_instrumented_demo.py --storage
    python run_hicache_instrumented_demo.py --disk-only
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from functools import wraps
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
LOG_FILE = Path('/tmp/hicache_instrumentation.jsonl')
STORAGE_DIR = Path('/tmp/hicache_storage')


def _setup_instrumentation():
    """Set up the instrumentation import hook before sglang is imported."""
    
    def log_call(method_name, duration_ms=None, data_size=None, extra_info=None):
        """Log a call to the instrumentation file."""
        try:
            entry = {
                'timestamp': time.time(),
                'method': method_name,
                'pid': os.getpid(),
                'duration_ms': duration_ms,
                'data_size': data_size,
            }
            if extra_info:
                entry['extra'] = extra_info
            with open(LOG_FILE, 'a') as f:
                f.write(json.dumps(entry) + '\n')
        except:
            pass

    def make_wrapper(orig_method, class_name, method_name):
        """Create instrumented wrapper."""
        full_name = f"{class_name}.{method_name}"
        
        @wraps(orig_method)
        def wrapper(self, *args, **kwargs):
            start = time.perf_counter()
            data_size = None
            extra_info = None
            try:
                import torch
                for a in args[:3]:
                    if isinstance(a, torch.Tensor):
                        data_size = a.numel()
                        break
                # For storage methods, try to capture key info
                if method_name in ('get', 'set', 'exists', 'batch_get', 'batch_set', 'batch_exists'):
                    if args and isinstance(args[0], str):
                        extra_info = {'key': args[0][:32] + '...' if len(args[0]) > 32 else args[0]}
                    elif args and isinstance(args[0], list) and args[0]:
                        extra_info = {'num_keys': len(args[0])}
            except:
                pass
            try:
                result = orig_method(self, *args, **kwargs)
                return result
            finally:
                log_call(full_name, (time.perf_counter() - start) * 1000, data_size, extra_info)
        return wrapper

    def patch_class(cls, class_name, methods):
        """Patch multiple methods on a class."""
        patched_count = 0
        for method_name in methods:
            if hasattr(cls, method_name):
                orig = getattr(cls, method_name)
                if callable(orig) and not hasattr(orig, '_instr'):
                    wrapped = make_wrapper(orig, class_name, method_name)
                    wrapped._instr = True
                    setattr(cls, method_name, wrapped)
                    patched_count += 1
        log_call("_patched", extra_info={"class": class_name, "methods": patched_count})

    # Hook into module loading
    _orig_import = __builtins__.__import__ if hasattr(__builtins__, '__import__') else __import__
    _patched = set()

    def _patching_import(name, *args, **kwargs):
        nonlocal _patched
        mod = _orig_import(name, *args, **kwargs)
        
        if 'hiradix_cache' in name and 'HiRadixCache' not in _patched:
            try:
                from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
                patch_class(HiRadixCache, 'HiRadixCache', [
                    'write_backup', 'write_backup_storage', 'load_back', 'init_load_back',
                    'evict', 'evict_host', 'check_hicache_events', 'prefetch_from_storage',
                    'match_prefix', 'insert', 'clear_storage_backend', '__init__'
                ])
                _patched.add('HiRadixCache')
            except:
                pass
        
        if 'cache_controller' in name and 'HiCacheController' not in _patched:
            try:
                from sglang.srt.managers.cache_controller import HiCacheController
                patch_class(HiCacheController, 'HiCacheController', [
                    'write', 'load', 'start_writing', 'start_loading',
                    'evict_device', 'evict_host', 'prefetch', 'write_storage',
                    'prefetch_thread_func', 'backup_thread_func',
                    '_page_get_zero_copy', '_generic_page_get',
                    '_page_set_zero_copy', '_generic_page_set',
                    '_storage_hit_query', '_page_transfer', '_page_backup',
                    '__init__'
                ])
                _patched.add('HiCacheController')
            except:
                pass
        
        # Patch storage backends
        if 'hicache_storage' in name and 'HiCacheFile' not in _patched:
            try:
                from sglang.srt.mem_cache.hicache_storage import HiCacheFile
                patch_class(HiCacheFile, 'HiCacheFile', [
                    'get', 'set', 'batch_get', 'batch_set', 'exists', 'clear', '__init__'
                ])
                _patched.add('HiCacheFile')
            except:
                pass
        
        return mod

    import builtins
    builtins.__import__ = _patching_import


_setup_instrumentation()

import dataclasses
import sglang as sgl
from sglang.srt.server_args import ServerArgs


def clear_log():
    """Clear the instrumentation log."""
    try:
        LOG_FILE.write_text('')
    except:
        pass


def read_log():
    """Read and aggregate the instrumentation log."""
    stats = defaultdict(lambda: {
        'call_count': 0,
        'total_time_ms': 0.0,
        'min_time_ms': float('inf'),
        'max_time_ms': 0.0,
        'total_data_size': 0,
        'pids': set()
    })
    
    try:
        with open(LOG_FILE, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    method = entry.get('method', 'unknown')
                    duration = entry.get('duration_ms', 0) or 0
                    data_size = entry.get('data_size', 0) or 0
                    pid = entry.get('pid', 0)
                    
                    stats[method]['call_count'] += 1
                    stats[method]['total_time_ms'] += duration
                    if duration > 0:
                        stats[method]['min_time_ms'] = min(stats[method]['min_time_ms'], duration)
                        stats[method]['max_time_ms'] = max(stats[method]['max_time_ms'], duration)
                    stats[method]['total_data_size'] += data_size
                    stats[method]['pids'].add(pid)
                except:
                    continue
    except FileNotFoundError:
        pass
    
    # Convert sets to lists and calculate averages
    result = {}
    for method, data in stats.items():
        data['pids'] = list(data['pids'])
        if data['call_count'] > 0:
            data['avg_time_ms'] = data['total_time_ms'] / data['call_count']
        if data['min_time_ms'] == float('inf'):
            data['min_time_ms'] = 0
        result[method] = dict(data)
    
    return result


def print_report():
    """Print the instrumentation report."""
    stats = read_log()
    
    print(f"\n{'='*80}")
    print("HICACHE INSTRUMENTATION REPORT")
    print(f"{'='*80}")
    
    # Filter out internal instrumentation entries
    user_stats = {k: v for k, v in stats.items() if not k.startswith('_')}
    internal_stats = {k: v for k, v in stats.items() if k.startswith('_')}
    
    if internal_stats:
        all_pids = set()
        for v in internal_stats.values():
            all_pids.update(v.get('pids', []))
        print(f"\n📋 Instrumentation applied in {len(all_pids)} process(es): {list(all_pids)}")
    
    controller_methods = sorted([k for k in user_stats.keys() if 'Controller' in k])
    cache_methods = sorted([k for k in user_stats.keys() if 'RadixCache' in k or 'HiRadixCache' in k])
    storage_methods = sorted([k for k in user_stats.keys() if 'File' in k or 'Storage' in k])
    other_methods = sorted([k for k in user_stats.keys() 
                           if k not in controller_methods + cache_methods + storage_methods])
    
    def print_section(methods, title):
        if not methods:
            return
        print(f"\n{title}:")
        print("-" * 75)
        print(f"{'Method':<50} {'Calls':<8} {'Avg(ms)':<10} {'Total(ms)':<10}")
        print("-" * 75)
        for method in methods:
            s = user_stats[method]
            avg = s.get('avg_time_ms', 0)
            print(f"{method:<50} {s['call_count']:<8} {avg:.3f}{'':>4} {s['total_time_ms']:.2f}")
            if s['total_data_size'] > 0:
                print(f"  └─ Data: {s['total_data_size']:,} tokens")
    
    print_section(controller_methods, "📦 HiCacheController Methods")
    print_section(cache_methods, "🌲 HiRadixCache Methods")
    print_section(storage_methods, "💾 Storage Backend Methods (Disk I/O)")
    print_section(other_methods, "🔧 Other Methods")
    
    # Summary
    total_calls = sum(s['call_count'] for s in user_stats.values())
    print(f"\n{'='*80}")
    print(f"SUMMARY: {total_calls} total HiCache method calls recorded")
    
    # Key metrics
    metrics = {
        'match_prefix': user_stats.get('HiRadixCache.match_prefix', {}).get('call_count', 0),
        'insert': user_stats.get('HiRadixCache.insert', {}).get('call_count', 0),
        'write': user_stats.get('HiCacheController.write', {}).get('call_count', 0),
        'write_backup': user_stats.get('HiRadixCache.write_backup', {}).get('call_count', 0),
        'write_storage': user_stats.get('HiCacheController.write_storage', {}).get('call_count', 0),
        'write_backup_storage': user_stats.get('HiRadixCache.write_backup_storage', {}).get('call_count', 0),
        'load': user_stats.get('HiCacheController.load', {}).get('call_count', 0),
        'load_back': user_stats.get('HiRadixCache.load_back', {}).get('call_count', 0),
        'prefetch': user_stats.get('HiCacheController.prefetch', {}).get('call_count', 0),
        'prefetch_from_storage': user_stats.get('HiRadixCache.prefetch_from_storage', {}).get('call_count', 0),
        'check_events': user_stats.get('HiRadixCache.check_hicache_events', {}).get('call_count', 0),
        # Disk operations
        'disk_get': user_stats.get('HiCacheFile.get', {}).get('call_count', 0),
        'disk_set': user_stats.get('HiCacheFile.set', {}).get('call_count', 0),
        'disk_batch_get': user_stats.get('HiCacheFile.batch_get', {}).get('call_count', 0),
        'disk_batch_set': user_stats.get('HiCacheFile.batch_set', {}).get('call_count', 0),
        'disk_exists': user_stats.get('HiCacheFile.exists', {}).get('call_count', 0),
        'page_get': user_stats.get('HiCacheController._generic_page_get', {}).get('call_count', 0),
        'page_set': user_stats.get('HiCacheController._generic_page_set', {}).get('call_count', 0),
        'storage_query': user_stats.get('HiCacheController._storage_hit_query', {}).get('call_count', 0),
    }
    
    print(f"\nKey Operations:")
    print(f"  • Cache lookups (match_prefix): {metrics['match_prefix']}")
    print(f"  • Cache insertions (insert): {metrics['insert']}")
    print(f"  • GPU→Host copies (write/write_backup): {metrics['write'] + metrics['write_backup']}")
    print(f"  • Host→GPU loads (load/load_back): {metrics['load'] + metrics['load_back']}")
    print(f"  • Event checks: {metrics['check_events']}")
    
    # Disk operations
    disk_reads = metrics['disk_get'] + metrics['disk_batch_get'] + metrics['page_get']
    disk_writes = metrics['disk_set'] + metrics['disk_batch_set'] + metrics['page_set']
    disk_prefetch = metrics['prefetch'] + metrics['prefetch_from_storage']
    disk_backup = metrics['write_storage'] + metrics['write_backup_storage']
    
    print(f"\n  💾 DISK OPERATIONS:")
    print(f"  • Disk reads (get/batch_get): {disk_reads}")
    print(f"  • Disk writes (set/batch_set): {disk_writes}")
    print(f"  • Prefetch from storage: {disk_prefetch}")
    print(f"  • Backup to storage: {disk_backup}")
    print(f"  • Storage hit queries: {metrics['storage_query']}")
    
    active = metrics['match_prefix'] > 0 or metrics['insert'] > 0 or metrics['check_events'] > 0
    if active:
        print(f"\n✅ HiCache system is ACTIVE and working!")
        if metrics['write_backup'] > 0:
            print(f"   ✓ KV cache is being written to host memory")
        if disk_writes > 0 or disk_backup > 0:
            print(f"   ✓ KV cache is being written to DISK storage")
        if disk_reads > 0 or disk_prefetch > 0:
            print(f"   ✓ KV cache is being loaded from DISK storage")
    else:
        print(f"\n⚠️  No core HiCache operations detected")
    
    print(f"{'='*80}\n")


def load_prompt_from_file(filepath: str, max_chars: int = None) -> str:
    """Load prompt from a text file, optionally truncating to max_chars."""
    if not os.path.isabs(filepath):
        filepath = os.path.join(SCRIPT_DIR, filepath)
    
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


def run_cache_demo(
    server_args: ServerArgs,
    prompt_file: str,
    delay_seconds: float,
):
    """Run the cache hit demo."""
    # Load full prompt content
    full_prompt = load_prompt_from_file(prompt_file)
    print(f"Loaded prompt from {prompt_file}: {len(full_prompt):,} chars (~{len(full_prompt)//4:,} tokens)")
    
    # Create sampling params
    sampling_params = {"temperature": 0.8, "top_p": 0.95, "max_new_tokens": 50}

    # Create engine
    llm = sgl.Engine(**dataclasses.asdict(server_args))

    # Define test cases
    test_cases = [
        (500, "Short prompt"),
        (800, "Short-medium prompt"),
        (1000, "Medium prompt"),
        (1500, "Medium-long prompt"),
        (2000, "Long prompt"),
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
        
        max_chars = token_size * 4
        prompt = full_prompt[:max_chars] if max_chars < len(full_prompt) else full_prompt
        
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
    
    avg_speedup = sum(r['speedup'] for r in all_results) / len(all_results)
    avg_time_saved = sum(r['time_saved_ms'] for r in all_results) / len(all_results)
    total_time_saved = sum(r['time_saved_ms'] for r in all_results)
    
    print(f"\nAverage speedup: {avg_speedup:.2f}x")
    print(f"Average time saved per request: {avg_time_saved:.2f} ms")
    print(f"Total time saved across all tests: {total_time_saved:.2f} ms")
    print(f"{'='*100}")
    
    cache_hit_count = sum(1 for r in all_results if r['second_cached'] > 0 or r['speedup'] > 1.5)
    print(f"\nCache hit verification: {cache_hit_count}/{len(all_results)} tests showed cache benefit")
    
    llm.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description="HiCache Instrumented Demo - Run cache hit demo with method instrumentation"
    )
    ServerArgs.add_cli_args(parser)
    
    parser.add_argument("--prompt-file", type=str, default="prompt.txt",
                        help="Path to a text file containing the prompt")
    parser.add_argument("--delay", type=float, default=3.0,
                        help="Delay in seconds between first and second request (default: 3.0)")
    parser.add_argument("--storage", action="store_true",
                        help="Enable disk storage backend (file-based)")
    parser.add_argument("--disk-only", action="store_true",
                        help="Test disk-only loads (runs demo twice, second time loads from disk)")
    
    args = parser.parse_args()
    
    clear_log()
    
    if args.storage or args.disk_only:
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        os.environ['SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR'] = str(STORAGE_DIR)
        if not args.disk_only:
            for f in STORAGE_DIR.glob('*.bin'):
                f.unlink()
    
    server_args = ServerArgs.from_cli_args(args)
    
    if not server_args.enable_hierarchical_cache:
        server_args.enable_hierarchical_cache = True
    if server_args.hicache_ratio is None:
        server_args.hicache_ratio = 2.0
    if server_args.hicache_write_policy is None:
        server_args.hicache_write_policy = 'write_through'
    
    if args.storage or args.disk_only:
        server_args.hicache_storage_backend = 'file'
        server_args.hicache_storage_prefetch_policy = 'wait_complete'
        server_args.hicache_storage_backend_extra_config = '{"prefetch_threshold": 1}'
    
    print("="*80)
    print("HiCache Instrumented Demo")
    if args.storage:
        print("  MODE: With Disk Storage Backend")
    if args.disk_only:
        print("  MODE: Disk-Only Load Test")
    print("="*80)
    print(f"\nInstrumentation log: {LOG_FILE}")
    if args.storage or args.disk_only:
        print(f"Storage directory: {STORAGE_DIR}")
    print()
    
    if args.disk_only:
        print("="*80)
        print("DISK-ONLY LOAD TEST")
        print("="*80)
        print("\nThis test will:")
        print("1. Run first pass to populate disk cache")
        print("2. Clear GPU and CPU cache (but keep disk)")
        print("3. Run second pass to load from disk only")
        print("-"*80)
        
        print("\n📝 PHASE 1: Populating disk cache...")
        run_cache_demo(server_args, args.prompt_file, args.delay)
        
        disk_files = list(STORAGE_DIR.glob('*.bin'))
        print(f"\n   Created {len(disk_files)} cache files on disk")
        if disk_files:
            total_size = sum(f.stat().st_size for f in disk_files)
            print(f"   Total size: {total_size / 1024 / 1024:.2f} MB")
        
        clear_log()
        
        # Disable metrics for PHASE 2 to avoid Prometheus multiprocess mmap file issues
        # (the mmap files get cleaned up when the first engine shuts down)
        server_args.enable_metrics = False
        
        print("\n" + "-"*80)
        print("📝 PHASE 2: Loading from disk only...")
        print("   (Engine will restart with empty GPU/CPU cache but existing disk cache)")
        print("-"*80 + "\n")
        
        # Second pass: should load from disk
        run_cache_demo(server_args, args.prompt_file, args.delay)
    else:
        run_cache_demo(server_args, args.prompt_file, args.delay)
    
    # Print instrumentation report
    print_report()
    
    # Print raw log statistics
    if LOG_FILE.exists():
        line_count = sum(1 for _ in open(LOG_FILE))
        print(f"📄 Raw log contains {line_count} entries")
        print(f"   View with: cat {LOG_FILE}")
    
    # Print storage stats
    if args.storage or args.disk_only:
        disk_files = list(STORAGE_DIR.glob('*.bin'))
        if disk_files:
            total_size = sum(f.stat().st_size for f in disk_files)
            print(f"\n💾 Disk storage: {len(disk_files)} files, {total_size / 1024 / 1024:.2f} MB")
            print(f"   Location: {STORAGE_DIR}")


if __name__ == '__main__':
    main()
