"""LLM persistence of factor steps along fixed dense K-FAC eigvecs (the LLM counterpart of the CE toy's part 5,
scripts/toy/lora_teacher_ce_sigma_curv.py `summary_persist`, whose definitions are mirrored here).

Inputs per run task: the kept checkpoints ckpt_step{t} with persist_probe.pt (lora_playground/persist_probe.py: per
probed pair, window step-Gram G_A = Σ ΔAᵀΔA (d_in x d_in), G_B = Σ ΔB ΔBᵀ (d_out x d_out), step count n, window
[start, end]); the dense K-FAC factors at the reference steps saved by scripts/diag/sigma_curvature.py --p4
--dense_save_pairs (A: S_in = mean x xᵀ, B: S_out = mean d dᵀ with sampled labels, same 16 contexts); part 1's
llm_<label>_step<t>.npz for ρ = Spearman(σ_i, h^GN_i) of the module at the window end.

Per probed module, side, reference step (basis v_j, λ_j = eigh of the dense factor there) and cumulative window [0, t]:
  E_j = Σ_windows v_jᵀ G v_j                  (summed step energy; A: Σ ||ΔA v_j||², B: Σ ||v_jᵀ ΔB||²)
  N_j = ||(X_t - X_0) v_j||²                  (A: X = A, B: X = Bᵀ; net displacement)
  π_j = N_j / (n E_j) ∈ [0, 1]                (Cauchy-Schwarz; a value > 1 means X_0 is wrong)
s_E, s_π, s_N = OLS slopes of log E, log π, log N on log λ over λ > 1e-7 λ_max (each with y > 0), as the toy.
X_0: B_0 = 0; A_0 rebuilt by lora_playground.train's own set_seed(seed) + build_model on the run's command (compile
off), which is the run's RNG path to the PEFT init. --origin 112 instead uses that checkpoint as X_0 (window [112, t]).

    python scripts/diag/llm_persist.py --task_dir <ckpt root>/task_1 --sc_dir <sigma_curvature out> --label <lb> \
        --out <json>
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.stats import spearmanr

LAM_FLOOR = 1e-7          # = lora_teacher_ce_sigma_curv.summary_persist's floor


def _loglin(x, y, floor):
    """= lora_teacher_ce_sigma_curv._loglin: OLS slope and R² of log y on log x over x > floor max(x), y > 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = (x > floor * x.max()) & (y > 0)
    lx, ly = np.log(x[m]), np.log(y[m])
    xc, yc = lx - lx.mean(), ly - ly.mean()
    b = (xc * yc).sum() / (xc * xc).sum()
    return float(b), float((xc * yc).sum() ** 2 / ((xc * xc).sum() * (yc * yc).sum())), m


def mod_key(name):
    return re.search(r"layers\.\d+\.\w+\.\w+_proj", name).group(0)


def adapter_AB(ckpt, keys):
    sd = load_file(os.path.join(ckpt, "adapter", "adapter_model.safetensors"))
    out = {}
    for k in keys:
        a = [v for n, v in sd.items() if f"{k}.lora_A" in n]
        b = [v for n, v in sd.items() if f"{k}.lora_B" in n]
        assert len(a) == 1 and len(b) == 1, (k, len(a), len(b))
        out[k] = (a[0].double(), b[0].double())
    return out


def init_A(cmd, keys, dev):
    """A_0 of the run: train.py's set_seed(args.seed) then build_model (the RNG path main() takes to the PEFT init;
    load_datasets / build_loaders draw no torch random numbers), compile off."""
    from transformers import set_seed
    from lora_playground.train import build_model, make_parser
    from lora_playground.utils import collect_lora_pairs_named
    argv = cmd.split()[1:]
    args = make_parser().parse_args(argv)
    args.compile = False
    set_seed(args.seed)
    peft, _, _ = build_model(args, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    out = {}
    for A, B, nm in collect_lora_pairs_named(peft.bare_model, "default"):
        k = mod_key(nm)
        if k in keys:
            assert float(B.abs().max()) == 0.0
            out[k] = A.detach().double().cpu()
    del peft
    torch.cuda.empty_cache()
    return out, args.seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_dir", required=True)
    ap.add_argument("--sc_dir", required=True, help="sigma_curvature out_dir (llm_*.npz, llm_meta.json)")
    ap.add_argument("--dense_dir", required=True)
    ap.add_argument("--label", required=True, help="sigma_curvature ckpt label prefix: <label>_s<step>")
    ap.add_argument("--refs", default="562,1125")
    ap.add_argument("--origin", type=int, default=0, help="0 = rebuilt init; else the kept step used as X_0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    steps = sorted(int(d.split("ckpt_step")[1]) for d in os.listdir(a.task_dir) if d.startswith("ckpt_step"))
    probes = {s: torch.load(os.path.join(a.task_dir, f"ckpt_step{s}", "persist_probe.pt")) for s in steps}
    names = probes[steps[-1]]["names"]
    keys = [mod_key(n) for n in names]
    prev = 0
    for s in steps:                                    # contiguous closed windows [prev, s]
        p = probes[s]
        assert p["closed"] and p["window_start"] == prev and p["window_end"] == s, (s, p["window_start"], p["closed"])
        assert p["n_steps"] == s - prev, (s, p["n_steps"])
        prev = s
    cmd = json.load(open(os.path.join(a.task_dir, f"ckpt_step{steps[-1]}", "meta.json")))["cfg_snapshot"]["command"]
    X = {s: adapter_AB(os.path.join(a.task_dir, f"ckpt_step{s}"), keys) for s in steps}
    if a.origin == 0:
        A0, seed = init_A(cmd, keys, torch.device("cuda"))
        origin = {k: (A0[k], torch.zeros_like(X[steps[0]][k][1])) for k in keys}
        origin_desc = f"init (A_0 rebuilt with seed {seed}, B_0 = 0)"
    else:
        origin = X[a.origin]
        origin_desc = f"ckpt_step{a.origin}"
    o_step = a.origin
    meta = json.load(open(os.path.join(a.sc_dir, "llm_meta.json")))
    sc_names = meta["names"]
    rec = dict(task_dir=a.task_dir, command=cmd, origin=origin_desc, origin_step=o_step, refs={}, sanity={})
    # sanity: π ≤ 1 per direction (Cauchy-Schwarz) needs the true X_0; also the init displacement against |A_0|
    if a.origin == 0:
        rec["sanity"]["A0_norm_vs_A112_disp"] = {
            k: [float(origin[k][0].norm()), float((X[steps[0]][k][0] - origin[k][0]).norm())] for k in keys}
    for ref in [int(x) for x in a.refs.split(",")]:
        dense = torch.load(os.path.join(a.dense_dir, f"dense_{a.label}_s{ref}_step{ref}.pt"))
        R = {}
        for nm, k in zip(names, keys):
            dk = [d for d in dense if mod_key(d) == k]
            assert len(dk) == 1, (k, list(dense))
            i_sc = [i for i, n in enumerate(sc_names) if mod_key(n) == k]
            assert len(i_sc) == 1
            for side in ("A", "B"):
                S = dense[dk[0]]["S_in" if side == "A" else "S_out"].double()
                lam, V = torch.linalg.eigh(0.5 * (S + S.T))
                lam = lam.numpy()
                rows = []
                Gcum, n = 0, 0
                for s in steps:
                    if s <= o_step:
                        continue
                    p = probes[s]
                    G = (p["G_A"] if side == "A" else p["G_B"])[nm].double()
                    Gcum = Gcum + G
                    n += p["n_steps"]
                    E = ((V.T @ Gcum) * V.T).sum(1).numpy()                 # v_jᵀ G v_j
                    D = X[s][k][0] - origin[k][0] if side == "A" else (X[s][k][1] - origin[k][1]).T
                    N = (D @ V).pow(2).sum(0).numpy()                       # ||D v_j||², D: r x d
                    pi = N / np.maximum(n * E, 1e-300)
                    sE, rE, m = _loglin(lam, E, LAM_FLOOR)
                    sP, rP, _ = _loglin(lam, pi, LAM_FLOOR)
                    sN, rN, _ = _loglin(lam, N, LAM_FLOOR)
                    rpl = spearmanr(lam[m], pi[m])[0]
                    lb = f"{a.label}_s{s}"
                    rho = None
                    f = os.path.join(a.sc_dir, f"llm_{lb}_step{s}.npz")
                    if os.path.exists(f):
                        d = np.load(f)
                        rho = float(spearmanr(d["sigma"][i_sc[0]], d["gn_sampled"][i_sc[0]])[0])
                    rows.append(dict(step=s, n=n, s_E=sE, r2_E=rE, s_pi=sP, r2_pi=rP, s_N=sN, r2_N=rN,
                                     resid=sN - sE - sP, rho_pi_lam=float(rpl), rho=rho, pi_max=float(pi.max()),
                                     pi_median=float(np.median(pi[m])), n_dirs=int(m.sum()),
                                     E_tot=float(E.sum()), N_tot=float(N.sum())))
                R[f"{k}/{side}"] = rows
                print(json.dumps(dict(ref=ref, mod=k, side=side, rows=[
                    {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in r.items()
                     if kk in ("step", "s_E", "s_pi", "s_N", "resid", "rho", "pi_max")} for r in rows])), flush=True)
        rec["refs"][str(ref)] = R
    rec["sec"] = time.time() - t0
    json.dump(rec, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
