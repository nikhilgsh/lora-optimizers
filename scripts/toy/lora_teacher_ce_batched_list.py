"""Run an explicit list of cells through the batched CE toy runner (scripts/toy/lora_teacher_ce_batched.py), for
targeted follow-ups a Cartesian grid cannot express (edge extensions per cell group, tuned-lr slope cells, probe
reruns). Each line of --cells is a JSON object overriding the shared knobs (ce.add_args defaults + the flags below):
opt, B, m, lr, seed and optionally a, beta, N, beta1, tau_max, zipf, bn_fracs, d1_fracs. Batching, workers and the
output rows are the runner's own (make_batches / _worker).

    python scripts/toy/lora_teacher_ce_batched_list.py --cells cells.jsonl --out runs.jsonl --base_scale 1 \
        --delta_scale 0.3 --procs 6
"""
import argparse
import json
import os
import time

import torch

import lora_teacher_ce as ce
import lora_teacher_ce_batched as tb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta1", type=float, default=None)
    ap.add_argument("--probe_window", type=int, default=4)
    ap.add_argument("--n_gbar", type=int, default=65536)
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--rec_fracs", default=",".join(f"{i / 40:g}" for i in range(1, 41)))
    ap.add_argument("--batch_by", default="opt_T", choices=["opt_T", "T", "all"])
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--step_compile", action=argparse.BooleanOptionalAction, default=None,
                    help="per-cell step_compile for every cell (the runner's --step_compile semantics; unset = its "
                         "default opts); a cell's own 'step_compile' key overrides")
    ce.add_args(ap)
    ap.set_defaults(T_ref=0)
    a_ = ap.parse_args()
    if a_.schedule != "linear":
        raise SystemExit("set non-linear schedules per cell ('schedule': 'constant' | 'wsd' with 'wsd_frac' | 'ramp' with 'ramp_w', 'ramp_r0')")
    rec_fracs = [float(x) for x in a_.rec_fracs.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = False
    probe = dict(bn_fracs=None, d1_fracs=None, probe_window=a_.probe_window, n_gbar=a_.n_gbar, K=a_.K, b=a_.b,
                 groups=a_.groups)
    cells = []
    for line in open(a_.cells):
        over = json.loads(line)
        unknown = set(over) - set(vars(a_)) - set(probe) - {"opt", "B", "m", "lr", "seed", "step_compile", "h1_diag", "gn_diag",
                                                                   "wsd_frac", "ramp_w", "ramp_r0", "sharp_fracs", "balance_fracs", "drain_t0", "drain_div",
                                                                   "drain_ckpt_frac", "drain_T0", "loss_kind", "quad_sigma"}
        if unknown:
            raise SystemExit(f"unknown cell keys {unknown}")
        cells.append(tb.cell_namespace(a_, **{**probe, "beta1": a_.beta1, **over}))
    batches = tb.make_batches(cells, a_.batch_by)
    batches.sort(key=lambda b: -sum(c.N // c.B for c in b) * len(b))
    os.makedirs(os.path.dirname(os.path.abspath(a_.out)), exist_ok=True)
    t0 = time.time()
    jobs = [(b, rec_fracs, a_.out, i) for i, b in enumerate(batches)]
    if a_.procs <= 1:
        stats = [tb._worker(j) for j in jobs]
    else:
        ctx = torch.multiprocessing.get_context("spawn")
        with ctx.Pool(min(a_.procs, len(jobs))) as pool:
            stats = pool.map(tb._worker, jobs, chunksize=1)
    wall = time.time() - t0
    print(json.dumps(dict(cells=len(cells), batches=len(batches), procs=a_.procs, wall_sec=round(wall, 1),
                          batch_secs=[s for _, s in stats])), flush=True)


if __name__ == "__main__":
    main()
