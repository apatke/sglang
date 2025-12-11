#!/usr/bin/env python3
"""
HiCache Instrumented Demo Runner

This script properly instruments the HiCache system by:
1. Creating a sitecustomize.py that patches HiCache classes when loaded
2. Running the demo with PYTHONPATH set to load the patches
3. Analyzing and reporting the results

Usage:
    python run_hicache_instrumented_demo.py [--quick]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
SGLANG_ROOT = SCRIPT_DIR
LOG_FILE = Path('/tmp/hicache_instrumentation.jsonl')

# Create the sitecustomize content that will be loaded by all Python processes
SITECUSTOMIZE_CONTENT = '''
"""
sitecustomize.py - Auto-patches HiCache for instrumentation

This is loaded automatically by Python in every process.
"""
import json
import os
import sys
import time
from functools import wraps

LOG_FILE = "{log_file}"

def log_call(method_name, duration_ms=None, data_size=None):
    """Log a call to the instrumentation file."""
    try:
        entry = {{
            'timestamp': time.time(),
            'method': method_name,
            'pid': os.getpid(),
            'duration_ms': duration_ms,
            'data_size': data_size,
        }}
        with open(LOG_FILE, 'a') as f:
            f.write(json.dumps(entry) + '\\n')
    except:
        pass

def make_wrapper(orig_method, class_name, method_name):
    """Create instrumented wrapper."""
    full_name = f"{{class_name}}.{{method_name}}"
    
    @wraps(orig_method)
    def wrapper(self, *args, **kwargs):
        start = time.perf_counter()
        data_size = None
        try:
            import torch
            for a in args[:3]:
                if isinstance(a, torch.Tensor):
                    data_size = a.numel()
                    break
        except:
            pass
        try:
            return orig_method(self, *args, **kwargs)
        finally:
            log_call(full_name, (time.perf_counter() - start) * 1000, data_size)
    return wrapper

def patch_class(cls, class_name, methods):
    """Patch multiple methods on a class."""
    for method_name in methods:
        if hasattr(cls, method_name):
            orig = getattr(cls, method_name)
            if callable(orig) and not hasattr(orig, '_instr'):
                wrapped = make_wrapper(orig, class_name, method_name)
                wrapped._instr = True
                setattr(cls, method_name, wrapped)
    log_call("_patched", extra_info={{"class": class_name}})

# Hook into HiCache module loading
_orig_import = __builtins__.__import__ if hasattr(__builtins__, '__import__') else __import__
_patched = set()

def _patching_import(name, *args, **kwargs):
    global _patched
    mod = _orig_import(name, *args, **kwargs)
    
    if 'hiradix_cache' in name and 'HiRadixCache' not in _patched:
        try:
            from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
            patch_class(HiRadixCache, 'HiRadixCache', [
                'write_backup', 'write_backup_storage', 'load_back', 'init_load_back',
                'evict', 'evict_host', 'check_hicache_events', 'prefetch_from_storage',
                'match_prefix', 'insert', '__init__'
            ])
            _patched.add('HiRadixCache')
        except:
            pass
    
    if 'cache_controller' in name and 'HiCacheController' not in _patched:
        try:
            from sglang.srt.managers.cache_controller import HiCacheController
            patch_class(HiCacheController, 'HiCacheController', [
                'write', 'load', 'start_writing', 'start_loading',
                'evict_device', 'evict_host', 'prefetch', 'write_storage', '__init__'
            ])
            _patched.add('HiCacheController')
        except:
            pass
    
    return mod

import builtins
builtins.__import__ = _patching_import
'''


def create_sitecustomize(temp_dir: Path) -> Path:
    """Create sitecustomize.py in the temp directory."""
    site_file = temp_dir / 'sitecustomize.py'
    content = SITECUSTOMIZE_CONTENT.format(log_file=str(LOG_FILE))
    site_file.write_text(content)
    return site_file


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
    
    if not user_stats:
        print("\n⚠️  No HiCache method calls were recorded!")
        print("   Possible reasons:")
        print("   - Hierarchical cache not enabled (use --enable-hierarchical-cache)")
        print("   - Instrumentation not loaded in scheduler process")
        print(f"{'='*80}\n")
        return
    
    # Group by component
    controller_methods = sorted([k for k in user_stats.keys() if 'Controller' in k])
    cache_methods = sorted([k for k in user_stats.keys() if 'Cache' in k and 'Controller' not in k])
    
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
        'load': user_stats.get('HiCacheController.load', {}).get('call_count', 0),
        'load_back': user_stats.get('HiRadixCache.load_back', {}).get('call_count', 0),
        'check_events': user_stats.get('HiRadixCache.check_hicache_events', {}).get('call_count', 0),
    }
    
    print(f"\nKey Operations:")
    print(f"  • Cache lookups (match_prefix): {metrics['match_prefix']}")
    print(f"  • Cache insertions (insert): {metrics['insert']}")
    print(f"  • GPU→Host copies (write/write_backup): {metrics['write'] + metrics['write_backup']}")
    print(f"  • Host→GPU loads (load/load_back): {metrics['load'] + metrics['load_back']}")
    print(f"  • Event checks: {metrics['check_events']}")
    
    active = metrics['match_prefix'] > 0 or metrics['insert'] > 0 or metrics['check_events'] > 0
    if active:
        print(f"\n✅ HiCache system is ACTIVE and working!")
        if metrics['write_backup'] > 0:
            print(f"   ✓ KV cache is being written to host memory")
        else:
            print(f"   ⚠ No host memory writes detected (may need more cache pressure)")
    else:
        print(f"\n⚠️  No core HiCache operations detected")
    
    print(f"{'='*80}\n")


def run_demo(quick: bool = False):
    """Run the cache demo with instrumentation."""
    
    # Create temp directory for sitecustomize
    temp_dir = Path(tempfile.mkdtemp(prefix='hicache_instr_'))
    
    try:
        # Create sitecustomize.py
        create_sitecustomize(temp_dir)
        
        # Clear the log
        clear_log()
        
        print("="*80)
        print("HiCache Instrumented Demo")
        print("="*80)
        print(f"\nInstrumentation log: {LOG_FILE}")
        print(f"Sitecustomize location: {temp_dir}")
        print()
        
        # Set up environment
        env = os.environ.copy()
        
        # Add temp dir to PYTHONPATH so sitecustomize.py is loaded
        python_path = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f"{temp_dir}:{SGLANG_ROOT}/python:{python_path}"
        
        # Ensure HuggingFace cache is set
        env['HF_HOME'] = os.environ.get('HF_HOME', '/home/ubuntu/apatke/.cache/huggingface')
        
        # Build the command
        demo_script = SGLANG_ROOT / 'examples' / 'runtime' / 'engine' / 'cache_hit_demo.py'
        
        cmd = [
            sys.executable, str(demo_script),
            '--model-path', 'meta-llama/Meta-Llama-3.1-8B-Instruct',
            '--enable-hierarchical-cache',
            '--hicache-ratio', '2.0',
            '--hicache-write-policy', 'write_through',
            '--prompt-file', 'prompt.txt',
            '--delay', '2' if quick else '3',
        ]
        
        print(f"Running command: {' '.join(cmd[:6])}...")
        print("-"*80)
        
        # Run the demo
        result = subprocess.run(
            cmd,
            cwd=str(SGLANG_ROOT),
            env=env,
            timeout=600,  # 10 minute timeout
        )
        
        print("-"*80)
        
        # Print instrumentation report
        print_report()
        
        # Print raw log statistics
        if LOG_FILE.exists():
            line_count = sum(1 for _ in open(LOG_FILE))
            print(f"📄 Raw log contains {line_count} entries")
            print(f"   View with: cat {LOG_FILE}")
        
        return result.returncode
        
    finally:
        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Run HiCache instrumented demo")
    parser.add_argument('--quick', action='store_true', help="Run with shorter delays")
    args = parser.parse_args()
    
    return run_demo(quick=args.quick)


if __name__ == '__main__':
    sys.exit(main())
