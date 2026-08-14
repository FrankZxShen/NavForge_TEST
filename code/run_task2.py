#!/usr/bin/env python3
"""Task 2 launcher — bypasses shell env issues."""
import subprocess, sys, os
os.chdir("/workdir/szx/NavForge_TEST/code")
sys.path.insert(0, ".")
from tools.stage_a import run_card30_task2 as r
r._ensure_llm_env()
# Force OMP limits
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import shutil
shutil.rmtree("/tmp/c30_work", ignore_errors=True)
# Run main
sys.argv = ["run_card30_task2", "--work", "/tmp/c30_work",
            "--n-draw", "8", "--n-per-cell", "3", "--workers", "1"]
r.main()
