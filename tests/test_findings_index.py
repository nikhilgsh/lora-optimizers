"""Findings index lint (results/findings_index/check.py) runs in the suite: index integrity, source anchors, and the
per-file ratchet on notes that state a result without an [F:<id>] reference. CPU only; no loader (--recompute is
run separately, it reads training logs)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_findings_index_check():
    r = subprocess.run([sys.executable, str(ROOT / "results/findings_index/check.py")], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
