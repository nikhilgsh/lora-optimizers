"""Look up findings in findings.jsonl.

  python results/findings_index/find.py polon PPCA            # all words must match (claim, tags, id, numbers, source)
  python results/findings_index/find.py --tag damping --status provisional
  python results/findings_index/find.py --id dside.cand-vs-polon.b16-9k --full
  python results/findings_index/find.py --check-paths         # every source / run path exists
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

INDEX = Path(__file__).with_name("findings.jsonl")
ROOT = Path(__file__).resolve().parents[2]


def load(index: Path = INDEX) -> list[dict]:
    return [json.loads(l) for l in index.read_text().splitlines() if l.strip()]


def _haystack(r: dict) -> str:
    return " ".join([r["id"], r["claim"], " ".join(r.get("tags", [])), json.dumps(r.get("numbers", {}), ensure_ascii=False),
                     r.get("source", ""), " ".join(r.get("runs", [])), json.dumps(r.get("tuple", {}))]).lower()


def run_path(p: str) -> str:
    """Strip a trailing annotation like ' (branch ...)'."""
    return p.split(" (")[0].strip()


def path_exists(p: str) -> bool:
    """Working-tree path (globs allowed) or `git:<ref>:<path>` for results that live only on another branch."""
    p = run_path(p)
    if p.startswith("git:"):
        import subprocess
        return subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", p[4:]], capture_output=True).returncode == 0
    return bool(glob.glob(str(ROOT / p))) if any(c in p for c in "*?[") else (ROOT / p).exists()


def check_paths(rows: list[dict]) -> list[str]:
    bad = []
    for r in rows:
        src, _, line = r["source"].rpartition(":")
        if not (ROOT / src).is_file():
            bad.append(f"{r['id']}: source missing {src}")
        elif int(line) > len((ROOT / src).read_text().splitlines()):
            bad.append(f"{r['id']}: source line {line} beyond end of {src}")
        bad += [f"{r['id']}: run path missing {p}" for p in r.get("runs", []) if not path_exists(p)]
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("words", nargs="*", help="case-insensitive substrings, all must match")
    ap.add_argument("--tag", action="append", default=[], help="tag substring (repeatable, all must match)")
    ap.add_argument("--status", help="established|provisional|refuted|superseded")
    ap.add_argument("--verification", help="unverified-copy|computed|verified")
    ap.add_argument("--id")
    ap.add_argument("--full", action="store_true", help="print the whole row")
    ap.add_argument("--check-paths", action="store_true")
    a = ap.parse_args(argv)
    rows = load()
    if a.check_paths:
        bad = check_paths(rows)
        print("\n".join(bad) or f"all source and run paths exist ({len(rows)} rows)")
        return 1 if bad else 0
    out = []
    for r in rows:
        if a.id and r["id"] != a.id:
            continue
        if a.status and r["status"] != a.status:
            continue
        if a.verification and r.get("verification") != a.verification:
            continue
        if any(not any(t.lower() in g.lower() for g in r.get("tags", [])) for t in a.tag):
            continue
        h = _haystack(r)
        if any(w.lower() not in h for w in a.words):
            continue
        out.append(r)
    for r in out:
        if a.full:
            print(json.dumps(r, indent=1, ensure_ascii=False))
            continue
        sup = f" -> {r['superseded_by']}" if r.get("superseded_by") else ""
        nums = ", ".join(f"{k}={v}" for k, v in r.get("numbers", {}).items())
        print(f"[{r['id']}] ({r['status']}{sup}; {r.get('verification')})\n  {r['claim']}\n  {nums}\n  src {r['source']}")
    print(f"{len(out)} of {len(rows)} findings", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
