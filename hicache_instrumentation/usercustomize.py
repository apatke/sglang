"""
usercustomize.py - Auto-load HiCache instrumentation

This file is automatically loaded by Python when placed in the PYTHONPATH.
It applies patches to HiCache classes to log all calls.

To use: Add the parent directory to PYTHONPATH or set PYTHONUSERBASE.
"""

import os
import sys

# Only apply if instrumentation is enabled
if os.environ.get('HICACHE_INSTRUMENT', '0') == '1':
    # Register an import hook to patch HiCache modules when they're imported
    import importlib.abc
    import importlib.machinery
    
    class HiCacheInstrumentationFinder(importlib.abc.MetaPathFinder):
        """Import hook that patches HiCache modules."""
        
        def __init__(self):
            self.patched_modules = set()
        
        def find_spec(self, fullname, path, target=None):
            # Check if this is a module we want to patch
            if fullname in ('sglang.srt.managers.cache_controller', 
                           'sglang.srt.mem_cache.hiradix_cache'):
                if fullname not in self.patched_modules:
                    # Schedule patching after import
                    self.patched_modules.add(fullname)
                    import threading
                    threading.Timer(0.1, self._patch_module, args=[fullname]).start()
            return None
        
        def _patch_module(self, module_name):
            try:
                if module_name == 'sglang.srt.managers.cache_controller':
                    from hicache_instrumentation import apply_patches
                    apply_patches()
                elif module_name == 'sglang.srt.mem_cache.hiradix_cache':
                    from hicache_instrumentation import apply_patches
                    apply_patches()
            except Exception:
                pass
    
    # Install the import hook
    sys.meta_path.insert(0, HiCacheInstrumentationFinder())
