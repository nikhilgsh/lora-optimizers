"""Speedup vs AdamW at 9000 steps for the diag / rank-k / dense arms, per lr.

Llama-3.2-1B, OpenMathInstruct-2, r = 256, global batch 16. Speedup = 1 / reach_fraction
of AdamW's final loss (lora_playground.leaderboard), median over repeats. Regenerates the
training table in docs/plans/diag_lowrank_polora.md.
"""
import argparse
import statistics as st

from lora_playground.leaderboard import reach_fraction, speedup_from_frac
from lora_playground.loader import load_runs

NEW = dict(basis_min_dim=None, basis_freeze_spectrum=False, basis_split_k=0,
           basis_share=None, basis_sketch_rows=0)


def match(**kw):
    kw = {**NEW, **kw}
    return lambda c: all((c.get(k) in (None, 0, False)) if v in (None, 0, False) else c.get(k) == v
                         for k, v in kw.items())


ARMS = {
    "diagonal PoLoRA": ("kl-diag-polar-lora", lambda c: c.get("precond_refresh_every") == 10),
    "oracle rank-64": ("kl-rotdiag-polar-lora", match(basis_rank_k=64)),
    "oracle rank-256": ("kl-rotdiag-polar-lora", match(basis_rank_k=256)),
    "dense P, Q (refresh 50)": ("kl-rotdiag-polar-lora",
                                match(basis_refresh_every=50, basis_rank_k=0, basis_max_dim=None)),
    "dense P, Q on sides <= 2048 only (refresh 50)": ("kl-rotdiag-polar-lora",
                                match(basis_refresh_every=50, basis_rank_k=0, basis_max_dim=2048)),
    "harness FD-4k rank-64": ("kl-rotdiag-polar-lora", match(basis_rank_k=64, basis_sketch_rows=256)),
    "harness FD-4k rank-256": ("kl-rotdiag-polar-lora", match(basis_rank_k=256, basis_sketch_rows=1024)),
    "harness Nyström rank-64": ("kl-rotdiag-polar-lora", match(basis_rank_k=64, basis_nystrom_cols=128)),
    "harness Nyström rank-256": ("kl-rotdiag-polar-lora", match(basis_rank_k=256, basis_nystrom_cols=320)),
}
for _k in (32, 64, 128, 256, 512, 1024, 2048):
    for _ref in (50, 200):
        for _live in (False, True):
            for _state in ("fp32", "compact"):
                ARMS[f"kl-lowrank k={_k} ref{_ref}{' live' if _live else ''}{' compact' if _state == 'compact' else ''}"] = (
                    "kl-lowrank-polar-lora",
                    (lambda k, ref, live, state: lambda c: c.get("lowrank_rank") == k
                     and c.get("lowrank_refresh_every") == ref
                     and bool(c.get("lowrank_live_spectrum")) == live
                     and (c.get("lowrank_state") or "fp32") == state
                     and (c.get("lowrank_innovation") or "off") == "off")(_k, _ref, _live, _state))


def step_speedups(target=0.3835, horizon=9000):
    """{arm label: {lr: (median speedup vs AdamW, median final eval loss)}} over completed runs."""
    table = {}
    for label, (opt, pred) in ARMS.items():
        out = {}
        for c, h in load_runs(where={"optimizer": opt, "model_name": "meta-llama/Llama-3.2-1B",
                                     "lora_r": 256}, warn_cross_commit=False):
            if "openmath" not in c.get("data_dir", "") or c.get("global_batch_size") != 16 or not pred(c):
                continue
            ev = [e for e in h if "eval_loss" in e]
            if max(e["step"] for e in ev) < horizon:
                continue
            out.setdefault(c["lr"], []).append(
                (speedup_from_frac(reach_fraction(ev, target, horizon)), ev[-1]["eval_loss"]))
        cells = {lr: (st.median(s for s, _ in v), st.median(l for _, l in v)) for lr, v in sorted(out.items())}
        if cells:
            table[label] = cells
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.3835, help="AdamW lr 1e-4 final loss at 9000")
    ap.add_argument("--horizon", type=int, default=9000)
    a = ap.parse_args()
    for label, cells in step_speedups(a.target, a.horizon).items():
        print(f"{label:34s} {({lr: (round(s, 2), round(l, 4)) for lr, (s, l) in cells.items()})}")


if __name__ == "__main__":
    main()
