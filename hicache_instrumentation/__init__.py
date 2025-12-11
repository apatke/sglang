"""
HiCache Instrumentation Package

This package provides instrumentation for the SGLang HiCache system.
It logs all HiCache calls to a file for analysis.
"""

import json
import os
import time
from collections import defaultdict
from functools import wraps
from typing import Any, Callable, Dict, List, Optional

# Log file location
INSTRUMENTATION_LOG_FILE = os.environ.get(
    'HICACHE_INSTRUMENTATION_LOG',
    '/tmp/hicache_instrumentation.jsonl'
)

_already_patched = False


def log_call(method_name: str, duration_ms: float = None, 
             data_size: int = None, extra_info: dict = None):
    """Log a HiCache call to the shared log file."""
    try:
        entry = {
            'timestamp': time.time(),
            'method': method_name,
            'pid': os.getpid(),
            'duration_ms': duration_ms,
            'data_size': data_size,
        }
        if extra_info:
            entry.update(extra_info)
        
        with open(INSTRUMENTATION_LOG_FILE, 'a') as f:
            f.write(json.dumps(entry) + '\n')
    except Exception:
        pass


def create_wrapper(original_method: Callable, class_name: str, method_name: str):
    """Create an instrumented wrapper for a method."""
    full_name = f"{class_name}.{method_name}"
    
    @wraps(original_method)
    def wrapper(self, *args, **kwargs):
        start_time = time.perf_counter()
        
        # Extract data size info
        data_size = None
        try:
            import torch
            for arg in args[:3]:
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
            log_call(full_name, duration_ms, data_size)
    
    return wrapper


def apply_patches():
    """Apply instrumentation patches to HiCache classes."""
    global _already_patched
    
    if _already_patched:
        return
    
    try:
        from sglang.srt.managers.cache_controller import HiCacheController
        
        controller_methods = [
            'write', 'load', 'start_writing', 'start_loading',
            'evict_device', 'evict_host', 'prefetch', 'write_storage',
        ]
        
        for method_name in controller_methods:
            if hasattr(HiCacheController, method_name):
                original = getattr(HiCacheController, method_name)
                if callable(original) and not hasattr(original, '_hicache_instrumented'):
                    wrapped = create_wrapper(original, "HiCacheController", method_name)
                    wrapped._hicache_instrumented = True
                    setattr(HiCacheController, method_name, wrapped)
        
        log_call("_instrumentation_applied", extra_info={"class": "HiCacheController"})
    except ImportError:
        pass
    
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
                if callable(original) and not hasattr(original, '_hicache_instrumented'):
                    wrapped = create_wrapper(original, "HiRadixCache", method_name)
                    wrapped._hicache_instrumented = True
                    setattr(HiRadixCache, method_name, wrapped)
        
        log_call("_instrumentation_applied", extra_info={"class": "HiRadixCache"})
    except ImportError:
        pass
    
    _already_patched = True


def read_log() -> Dict[str, Any]:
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
        with open(INSTRUMENTATION_LOG_FILE, 'r') as f:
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
    
    # Convert and calculate averages
    result = {}
    for method, data in stats.items():
        data['pids'] = list(data['pids'])
        if data['call_count'] > 0:
            data['avg_time_ms'] = data['total_time_ms'] / data['call_count']
        if data['min_time_ms'] == float('inf'):
            data['min_time_ms'] = 0
        result[method] = dict(data)
    
    return result


def print_report(header: str = "HiCache Instrumentation Report"):
    """Print a formatted report."""
    stats = read_log()
    
    print(f"\n{'='*80}")
    print(f"{header}")
    print(f"{'='*80}")
    
    # Filter out internal instrumentation entries
    user_stats = {k: v for k, v in stats.items() if not k.startswith('_')}
    
    if not user_stats:
        print("⚠️  No HiCache calls were recorded!")
        print("   This likely means hierarchical caching is not enabled,")
        print("   or the instrumentation was not loaded in the scheduler process.")
        print(f"{'='*80}\n")
        return
    
    # Check which processes the instrumentation was applied in
    internal_stats = {k: v for k, v in stats.items() if k.startswith('_')}
    if internal_stats:
        pids = set()
        for v in internal_stats.values():
            pids.update(v.get('pids', []))
        print(f"\n📋 Instrumentation was applied in processes: {list(pids)}")
    
    # Group by component
    controller_methods = [k for k in user_stats.keys() if 'Controller' in k]
    cache_methods = [k for k in user_stats.keys() if 'Cache' in k and 'Controller' not in k]
    
    def print_method_stats(methods: List[str], section_name: str):
        if not methods:
            return
        print(f"\n{section_name}:")
        print("-" * 70)
        print(f"{'Method':<45} {'Calls':<10} {'Avg(ms)':<10} {'Total(ms)':<12}")
        print("-" * 70)
        for method in sorted(methods):
            s = user_stats[method]
            print(f"{method:<45} {s['call_count']:<10} {s.get('avg_time_ms', 0):.3f}{'':>4} {s['total_time_ms']:.2f}")
            if s['total_data_size'] > 0:
                print(f"  └─ Data: {s['total_data_size']:,} tokens")
    
    print_method_stats(controller_methods, "📦 HiCacheController Methods")
    print_method_stats(cache_methods, "🌲 HiRadixCache Methods")
    
    # Summary
    total_calls = sum(s['call_count'] for s in user_stats.values())
    print(f"\n{'='*80}")
    print(f"SUMMARY: {total_calls} total HiCache-related calls")
    
    # Key indicators
    write_calls = user_stats.get('HiCacheController.write', {}).get('call_count', 0)
    load_calls = user_stats.get('HiCacheController.load', {}).get('call_count', 0)
    backup_calls = user_stats.get('HiRadixCache.write_backup', {}).get('call_count', 0)
    load_back_calls = user_stats.get('HiRadixCache.load_back', {}).get('call_count', 0)
    match_calls = user_stats.get('HiRadixCache.match_prefix', {}).get('call_count', 0)
    insert_calls = user_stats.get('HiRadixCache.insert', {}).get('call_count', 0)
    check_calls = user_stats.get('HiRadixCache.check_hicache_events', {}).get('call_count', 0)
    
    print(f"\nKey Operations:")
    print(f"  • Cache match_prefix calls: {match_calls}")
    print(f"  • Cache insert calls: {insert_calls}")
    print(f"  • Device → Host writes (write): {write_calls}")
    print(f"  • Host → Device loads: {load_calls}")
    print(f"  • Cache backup triggers (write_backup): {backup_calls}")
    print(f"  • Cache load-back triggers: {load_back_calls}")
    print(f"  • HiCache event checks: {check_calls}")
    
    if match_calls > 0 or insert_calls > 0 or check_calls > 0:
        print(f"\n✅ HiCache system is ACTIVE and being used!")
        if backup_calls > 0 or write_calls > 0:
            print(f"   ✓ KV cache is being backed up to host memory ({backup_calls} backups, {write_calls} writes)")
        if load_calls > 0 or load_back_calls > 0:
            print(f"   ✓ KV cache is being loaded from host memory")
    else:
        print(f"\n⚠️  HiCache operations not detected")
    
    print(f"{'='*80}\n")


def clear_log():
    """Clear the instrumentation log file."""
    try:
        open(INSTRUMENTATION_LOG_FILE, 'w').close()
    except:
        pass
