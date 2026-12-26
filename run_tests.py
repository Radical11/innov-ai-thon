"""Run every test, one process per test file, all at the same time:  python run_tests.py"""
import glob
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
jobs = [(os.path.basename(p), subprocess.Popen([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", os.path.basename(p)],
                                               cwd=here, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        for p in sorted(glob.glob(os.path.join(here, "tests", "test_*.py")))]
failed = 0
for name, job in jobs:
    out = job.communicate()[0]
    ok = job.returncode == 0
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {out.strip().splitlines()[-3] if ok else out}")
sys.exit(bool(failed))
