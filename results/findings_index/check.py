"""Lint that keeps the findings index complete and pointing at real data.

Checks
  1. index:     ids unique; required fields; status/verification enums; superseded_by names an existing id;
                source path:line exists; every run path exists (globs allowed).
  2. anchor:    for `unverified-copy` rows, at least one of the row's numbers still appears within +-2 lines of the
                source line (catches a note edited under the row).
  3. notes:     every paragraph/table block in docs/notes/**.md and docs/plans/*.md that states a numeric result
                (eval-loss-like 0.2xxx-0.7xxx with >= 4 decimals, a signed delta, or "N sigma") must carry a
                `[F:<id>]` reference in the block or the block just above it. Unknown `[F:<id>]` refs are errors.
                Existing debt is grandfathered per file in check_baseline.json (ratchet: a file may not get worse).
  4. recompute: (--recompute) rows with a `compute` spec are re-read from their logs (`jsonl_log`) or from
                `lora_playground.loader.load_runs` (`load_runs`) and must match the stored numbers to the printed
                precision. Needs the project env for `load_runs` rows.

  python results/findings_index/check.py                    # 1-3, ratchet against baseline
  python results/findings_index/check.py --recompute        # + 4
  python results/findings_index/check.py --write-baseline   # accept current note debt (only when shrinking it)
  python results/findings_index/check.py --list-unreferenced docs/notes/theta_handoff.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))  # bootstrap: sibling script, not a package
from find import INDEX, load, path_exists  # noqa: E402

BASELINE = HERE / "check_baseline.json"
STATUS = {"established", "provisional", "refuted", "superseded"}
VERIFICATION = {"unverified-copy", "computed", "verified"}
REQUIRED = ["id", "claim", "numbers", "tuple", "runs", "commit", "status", "tags", "source", "verification"]
TUPLE_KEYS = {"model", "data", "rank", "batch", "steps", "lr", "seed", "data_pipeline_version"}
NOTE_GLOBS = ["docs/notes/*.md", "docs/notes/*/*.md", "docs/plans/*.md"]
GENERATED = {"docs/notes/leaderboard.md"}  # written by scripts/analysis/build_leaderboard_doc.py; the script is the reference

REF = re.compile(r"\[F:([A-Za-z0-9_.\-]+)\]")
LOSS = re.compile(r"(?<![\d.])0\.[2-7]\d{3,5}(?![\d])")
DELTA = re.compile(r"(?<![\w.])[+−]\s?\d+(?:\.\d+)?(?:\s?e\s?[−-]\d+|\s?×\s?10)")
SIGMA = re.compile(r"\d(?:\.\d+)?\s?σ")


def _norm(s: str) -> str:
    return s.replace("−", "-").replace("–", "-").replace(" ", "")


def check_index(rows: list[dict]) -> list[str]:
    errs, ids = [], Counter(r.get("id") for r in rows)
    errs += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    for r in rows:
        rid = r.get("id", "?")
        errs += [f"{rid}: missing field {k}" for k in REQUIRED if k not in r]
        if r.get("status") not in STATUS:
            errs.append(f"{rid}: bad status {r.get('status')}")
        if r.get("verification") not in VERIFICATION:
            errs.append(f"{rid}: bad verification {r.get('verification')}")
        if r.get("status") == "superseded" and r.get("superseded_by") not in ids:
            errs.append(f"{rid}: superseded_by {r.get('superseded_by')} is not an id")
        if missing := TUPLE_KEYS - set(r.get("tuple", {})):
            errs.append(f"{rid}: tuple lacks {sorted(missing)}")
        src, _, line = r.get("source", "").rpartition(":")
        if not (ROOT / src).is_file():
            errs.append(f"{rid}: source missing {src}")
            continue
        lines = (ROOT / src).read_text().splitlines()
        if not line.isdigit() or int(line) > len(lines):
            errs.append(f"{rid}: source line {line} invalid for {src}")
            continue
        errs += [f"{rid}: run path missing {p}" for p in r.get("runs", []) if not path_exists(p)]
        if r["verification"] == "unverified-copy":
            i = int(line) - 1
            window = _norm(" ".join(lines[max(0, i - 2): i + 3]))
            if not any(_norm(str(v)) in window for v in r["numbers"].values()):
                errs.append(f"{rid}: no stored number found near {r['source']} (note edited? re-anchor the row)")
    return errs


def _blocks(text: str):
    """Yield (first_line_no, block_text) for blank-line-separated blocks outside code fences."""
    cur, start, fence = [], 0, False
    for n, l in enumerate(text.splitlines(), 1):
        if l.strip().startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        if l.strip():
            if not cur:
                start = n
            cur.append(l)
        elif cur:
            yield start, "\n".join(cur)
            cur = []
    if cur:
        yield start, "\n".join(cur)


def is_result(block: str) -> bool:
    return bool(LOSS.search(block) or DELTA.search(block) or SIGMA.search(block))


def scan_notes(ids: set[str]):
    per_file, unknown, unref = {}, [], {}
    for g in NOTE_GLOBS:
        for p in sorted(ROOT.glob(g)):
            rel = str(p.relative_to(ROOT))
            if rel in GENERATED:
                continue
            prev, n_bad, bad_lines = "", 0, []
            for start, b in _blocks(p.read_text()):
                unknown += [f"{rel}:{start}: unknown ref F:{i}" for i in REF.findall(b) if i not in ids]
                if is_result(b) and not REF.search(b) and not REF.search(prev):
                    n_bad += 1
                    bad_lines.append(start)
                prev = b
            per_file[rel] = n_bad
            unref[rel] = bad_lines
    return per_file, unknown, unref


def _eval_at(path: Path, field: str, step: int):
    for l in path.read_text().splitlines():
        if l.startswith("{") and f'"step": {step}' in l:
            try:
                d = json.loads(l)
            except json.JSONDecodeError:
                continue
            if d.get("event") == "eval" and d.get("step") == step:
                return d.get(field)
    return None


def _match(stored: str, value: float) -> bool:
    dec = len(str(stored).split(".")[-1]) if "." in str(stored) else 0
    return abs(float(stored) - value) <= 0.5 * 10 ** -dec + 1e-12


def recompute(rows: list[dict]) -> list[str]:
    errs = []
    for r in rows:
        c = r.get("compute")
        if not c:
            continue
        got = {}
        if c["kind"] == "jsonl_log":
            for k, p in c["values"].items():
                got[k] = _eval_at(ROOT / p, c["field"], c["step"])
        elif c["kind"] == "load_runs":
            sys.path.insert(0, str(ROOT))
            from lora_playground.loader import load_runs
            runs = load_runs(where=c["where"], logs_root=str(ROOT / "logs"), warn_cross_commit=False)
            for k, keyval in c["values"].items():
                hits = [h for cfg, h in runs if cfg.get(c["key"]) == keyval]
                if len(hits) != 1:
                    errs.append(f"{r['id']}: {k}: load_runs found {len(hits)} runs with {c['key']}={keyval}")
                    continue
                got[k] = next((e.get(c["field"]) for e in hits[0] if e.get("step") == c["step"] and c["field"] in e), None)
        for k, v in got.items():
            if v is None:
                errs.append(f"{r['id']}: {k}: no {c['field']} at step {c['step']}")
            elif not _match(r["numbers"][k], v):
                errs.append(f"{r['id']}: {k}: stored {r['numbers'][k]} != recomputed {v:.6f}")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--list-unreferenced", metavar="NOTE")
    a = ap.parse_args(argv)
    rows = load(INDEX)
    ids = {r["id"] for r in rows}
    errs = check_index(rows)
    per_file, unknown, unref = scan_notes(ids)
    errs += unknown
    if a.list_unreferenced:
        print(a.list_unreferenced, "unreferenced result blocks start at lines:", unref.get(a.list_unreferenced))
        return 0
    if a.write_baseline:
        BASELINE.write_text(json.dumps(per_file, indent=1, sort_keys=True) + "\n")
        print(f"baseline written: {sum(per_file.values())} unreferenced result blocks in {len(per_file)} files")
    base = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    grew = [f"{f}: {n} unreferenced result blocks (baseline {base.get(f, 0)})" for f, n in per_file.items()
            if n > base.get(f, 0)]
    errs += grew
    if a.recompute:
        errs += recompute(rows)
    n_files = sum(1 for n in per_file.values() if n)
    print(f"index: {len(rows)} rows; notes: {sum(per_file.values())} unreferenced result blocks in "
          f"{n_files}/{len(per_file)} files; {len(grew)} files above baseline")
    print("\n".join(errs) or "OK")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
