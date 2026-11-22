"""Realized head-block-base metric vs realized Nystrom metric against the d-side truth T (head_block_base validation).

TRUTH as scripts/diag/dside_kl_fit.py: one-sided recipe, T_B = E[g_B g_Bᵀ]/r, T_A = E[g_Aᵀ g_A]/r for the B128 factor
gradient at a frozen checkpoint (U-statistic over M microbatches, ustat_T), damped T̃ = T/λ_max + δI (structure_kl.damp).

REALIZED METRICS (what the checkpoint's NEXT step applies, LowRankCurvatureWhitenLoRA.realized_dside_metric):
  hblk  head_block_base=on : H̃^1/2 (I + U(K-I)Uᵀ) H̃^1/2, H̃ = blockdiag_h(H_b/x_max + δI)
  nys   head_block_base=off: D^1/2 (I + U(K-I)Uᵀ) D^1/2 (the recipe)
ORACLES (from T̃ itself): diagT = diag T̃; head = blockdiag_h T̃; orc256 = diag T̃ + top-256 KL-mass correction
(structure_kl.lowrank); head_r256 = blockdiag_h(T̃) base + rank-256 correction in its whitened coordinates.
Each branch's realized metric is scored against BOTH branches' truths (the two branches start at the same step-281
state and see the same batches), so every comparison below is at one truth.

KL(T̃‖M) at M's best overall scale (head_tail.kl_best_scale), nats. Step error as dside_step_err: Ḡ = B128 mean
gradient, W = M^-1/2; lin = 1 - cos(Ḡ W, Ḡ T̃^-1/2) (A; B: W Ḡ), polar = 1 - cos(msign(ḠW)W, same with T̃).
closed = (KL nys - KL hblk) / (KL nys - KL head_r256): the fraction of realized Nystrom's gap to the head-block +
rank-256 oracle that the realized head-block metric closes; adv (json "retained") = (KL nys - KL hblk) /
(KL orc256 - KL head_r256): the realized gain over the oracles' gain from the same base swap.

Usage (GPU):  python scripts/diag/head_block_score.py gpu --ckpt <ckpt_step600> --acc_out <ceph .pt> --n_draws 48
       (CPU/GPU) python scripts/diag/head_block_score.py score --acc on=<a.pt>,off=<b.pt> --out <json>
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
import dside_kl_fit  # noqa: E402
from dside_kl_fit import ustat_T  # noqa: E402
from dside_step_err import cos, msign, psd_pow  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from structure_kl import damp, logdet, lowrank  # noqa: E402

SIDES = (("q_proj", "B"), ("k_proj", "B"), ("v_proj", "B"), ("o_proj", "A"))
HEAD_DIM = 64


def gpu(a):
    """dside_kl_fit.gpu_pass (truth accumulators) plus the realized dense metrics of the head sides, read from the
    same optimizer object after the checkpoint load (used_state is wrapped to capture it)."""
    real = {}
    orig = dside_kl_fit.used_state

    def capture(opt, idx):
        out = orig(opt, idx)
        for i in idx:
            A, B = opt.pairs[i]
            for s, d in (("A", A.shape[1]), ("B", B.shape[0])):
                if d <= 2048:            # the head sides are 2048 (q B, o A) / 512 (k, v B); skip the 8192 MLP sides
                    real[f"{i}|{s}"] = opt.realized_dside_metric(i, s).float()
        real["_head_block_base"] = getattr(opt, "head_block_base", "off")
        real["_hb_layout"] = getattr(opt, "_hb_layout", None)
        return out

    dside_kl_fit.used_state = capture
    a.keep_mb = 0
    a.k = 256
    pay = dside_kl_fit.gpu_pass(a, time.time())
    pay["realized"] = {k: v for k, v in real.items() if not k.startswith("_")}
    pay["meta"]["head_block_base"] = real["_head_block_base"]
    torch.save(pay, a.acc_out)
    print(json.dumps({"event": "saved", "out": a.acc_out, "head_block_base": real["_head_block_base"],
                      "n_realized": len(pay["realized"])}), flush=True)


def truth(pay, i, s, dev):
    meta = pay["meta"]
    M, accum, r = meta["M"], meta["accum"], meta["lora_r"]
    g = lambda k: pay["acc"][f"{i}|{k}"].to(dev).double()
    H, S = g(f"H{s}0") + g(f"H{s}1"), g(f"S{s}0") + g(f"S{s}1")
    T = ustat_T(H, S if s == "A" else S.T, M, accum, r)
    return T, accum * S / M


def score_one(T, Gbar, side, delta, mets, k=256):
    Tt = damp(T, delta)
    ldT = logdet(Tt)
    d = Tt.shape[0]
    nh = d // HEAD_DIM
    blocks = [Tt[b * HEAD_DIM:(b + 1) * HEAD_DIM, b * HEAD_DIM:(b + 1) * HEAD_DIM] for b in range(nh)]
    base = (torch.block_diag(*[psd_pow(b, 0.5) for b in blocks]), torch.block_diag(*[psd_pow(b, -0.5) for b in blocks]))
    allm = dict(mets)
    allm.update(diagT=torch.diag(Tt.diagonal()), head=torch.block_diag(*blocks), orc256=lowrank(Tt, k),
                head_r256=lowrank(Tt, k, base))
    WT = psd_pow(Tt, -0.5)
    ap = (lambda G, W: G @ W) if side == "A" else (lambda G, W: W @ G)
    pol = (lambda G, W: msign(G @ W) @ W) if side == "A" else (lambda G, W: W @ msign(W @ G))
    out = {}
    for n, Mx in allm.items():
        Mx = 0.5 * (Mx + Mx.T)
        W = psd_pow(Mx, -0.5)
        out[n] = dict(kl=kl_best_scale(Tt, Mx, ldT), lin=1 - cos(ap(Gbar, W), ap(Gbar, WT)),
                      polar=1 - cos(pol(Gbar, W), pol(Gbar, WT)))
    for n in out:
        out[n]["closed"] = 1 - out[n]["kl"] / out["diagT"]["kl"]
    return out


def score(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pays = {}
    for kv in a.acc.split(","):
        name, path = kv.split("=")
        pays[name] = torch.load(path, map_location="cpu", weights_only=False)
    assert set(pays) == {"on", "off"}, set(pays)
    assert pays["on"]["meta"]["head_block_base"] == "on" and pays["off"]["meta"]["head_block_base"] == "off"
    names = {int(i): tuple(v) for i, v in pays["on"]["meta"]["names"].items()}
    assert names == {int(i): tuple(v) for i, v in pays["off"]["meta"]["names"].items()}
    rows = []
    for tname, pay in pays.items():
        delta = pay["meta"]["delta"]
        for i, (L, mod) in sorted(names.items()):
            for m_, s in SIDES:
                if mod != m_:
                    continue
                T, Gbar = truth(pay, i, s, dev)
                mets = {"hblk": pays["on"]["realized"][f"{i}|{s}"].to(dev).double(),
                        "nys": pays["off"]["realized"][f"{i}|{s}"].to(dev).double()}
                sc = score_one(T, Gbar, s, delta, mets)
                kl = {n: v["kl"] for n, v in sc.items()}
                row = dict(truth=tname, step=pay["meta"]["step"], M=pay["meta"]["M"], layer=L, module=mod, side=s,
                           d=T.shape[0], scores=sc, kl_ratio_nys_over_hblk=kl["nys"] / kl["hblk"],
                           retained=((kl["nys"] - kl["hblk"]) / (kl["orc256"] - kl["head_r256"])
                                     if kl["orc256"] - kl["head_r256"] > 1e-9 else float("nan")))
                rows.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                                  if k != "scores"} | {f"kl_{n}": round(v, 2) for n, v in kl.items()}), flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {n: {k: v for k, v in p["meta"].items() if k not in ("names", "gnorms")} for n, p in pays.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), meta=meta, git_commit=commit, rows=rows), open(a.out, "w"), indent=1)


def branch_losses(log):
    ev, tr, tsec = {}, {}, []
    for line in open(log):
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event") == "eval":
            ev[e["step"]] = e["eval_loss"]
        elif e.get("event") == "train_step" and "train_loss" in e:
            tr[e["step"]] = e["train_loss"]
    return ev, tr


def summarize(a):
    R = json.load(open(a.json))
    rows = R["rows"]
    L = []
    w = L.append
    w("DEFINITIONS (scripts/diag/head_block_score.py). Truth T = E[g gᵀ]/r of the B128 factor gradient at a frozen "
      "checkpoint (one-sided recipe; dside_kl_fit.ustat_T, M microbatches), T̃ = T/λ_max + δI (δ = 1e-4).")
    w("Branches: from the B128 Nystrom WSD50 lr0.20 recipe's task_1 ckpt_step281, steps 282-600 on the parent's own "
      "batches (--resume_replay_original_dataloader), head_block_base on vs off, Nystrom refreshes at 400 and 600; "
      "scored at each branch's ckpt_step600 (the metric step 601 applies).")
    w("Realized metrics (LowRankCurvatureWhitenLoRA.realized_dside_metric): hblk = H̃^1/2 (I + U(K-I)Uᵀ) H̃^1/2, "
      "H̃ = blockdiag_64(H_b/x_max + δI) (on branch); nys = D^1/2 (I + U(K-I)Uᵀ) D^1/2 (off branch).")
    w("Oracles from T̃: diagT = diag T̃; head = blockdiag_64 T̃; orc256 = diag T̃ + top-256 KL-mass correction "
      "(structure_kl.lowrank); head_r256 = blockdiag_64(T̃) base + rank-256 correction in its whitened coordinates.")
    w("KL = KL(T̃‖M) at M's best overall scale (nats). nys/hblk = KL(nys)/KL(hblk) (>1: head-block base better). "
      "closed = (KL nys - KL hblk)/(KL nys - KL head_r256): fraction of realized Nystrom's gap to the head-block + "
      "rank-256 oracle that the realized head-block metric closes. adv = (KL nys - KL hblk)/(KL orc256 - KL head_r256): "
      "realized gain over the oracles' gain from the same base swap (> 1 when realized Nystrom sits far above its oracle).")
    w("Step: Ḡ = B128 mean gradient, W = M^-1/2; lin = 1-cos(ḠW, ḠT̃^-1/2) (A; B: WḠ), polar = 1-cos of "
      "msign(ḠW)W vs the same with T̃ (dside_step_err definitions).")
    w("Each truth (on-branch state, off-branch state) scores BOTH realized metrics.")
    w(f"git_commit {R['git_commit']}; M = {R['meta']['on']['M']} microbatches per truth.")
    w("")
    w("GATE (stated before the run): proceed to an LLM run only if the realized metric cuts KL by >= 2x on q_B and "
      "k_B vs realized Nystrom (nys/hblk >= 2).")
    w("")
    w("TABLE 1. KL(T̃‖M), nats.")
    w(f"{'truth':>5} {'L':>3} {'side':>5} {'d':>5} | {'hblk':>8} {'nys':>8} {'nys/hblk':>8} | {'diagT':>8} {'head':>8} "
      f"{'orc256':>8} {'head_r256':>9} | {'closed':>6} {'adv':>6}")
    gate = []
    for r in rows:
        k = {n: v["kl"] for n, v in r["scores"].items()}
        sd = f"{r['module'][0]}_{r['side']}"
        w(f"{r['truth']:>5} {r['layer']:>3} {sd:>5} {r['d']:>5} | {k['hblk']:8.1f} {k['nys']:8.1f} "
          f"{r['kl_ratio_nys_over_hblk']:8.2f} | {k['diagT']:8.1f} {k['head']:8.1f} {k['orc256']:8.1f} "
          f"{k['head_r256']:9.1f} | {(k['nys'] - k['hblk']) / (k['nys'] - k['head_r256']):6.2f} {r['retained']:6.2f}")
        if sd in ("q_B", "k_B"):
            gate.append(r["kl_ratio_nys_over_hblk"])
    w("")
    w("TABLE 2. Step error 1-cos against T̃ (lin / polar).")
    w(f"{'truth':>5} {'L':>3} {'side':>5} | {'hblk':>19} {'nys':>19} {'head_r256':>19} {'orc256':>19}")
    for r in rows:
        sc = r["scores"]
        f = lambda n: f"{sc[n]['lin']:.2e}/{sc[n]['polar']:.2e}"
        w(f"{r['truth']:>5} {r['layer']:>3} {r['module'][0] + '_' + r['side']:>5} | {f('hblk'):>19} {f('nys'):>19} "
          f"{f('head_r256'):>19} {f('orc256'):>19}")
    if a.logs:
        w("")
        w("TABLE 3. Branch losses (same batches). eval = held-out eval_loss; train = mean train_loss over the window.")
        evs = {arm: branch_losses(os.path.join(a.logs, f"branch_{arm}.log")) for arm in ("on", "off")}
        steps = sorted(set(evs["on"][0]) & set(evs["off"][0]))
        for st in steps:
            w(f"  eval step {st}: on {evs['on'][0][st]:.5f}  off {evs['off'][0][st]:.5f}  "
              f"on-off {evs['on'][0][st] - evs['off'][0][st]:+.5f}")
        for lo, hi in ((282, 400), (401, 500), (501, 600)):
            m = {arm: [v for s_, v in evs[arm][1].items() if lo <= s_ <= hi] for arm in evs}
            if all(m.values()):
                mo, mf = sum(m["on"]) / len(m["on"]), sum(m["off"]) / len(m["off"])
                w(f"  train {lo}-{hi}: on {mo:.5f}  off {mf:.5f}  on-off {mo - mf:+.5f} (n={len(m['on'])})")
    w("")
    w(f"GATE VERDICT: min over q_B, k_B rows of nys/hblk = {min(gate):.2f} -> "
      f"{'PASS' if min(gate) >= 2 else 'FAIL'} (threshold 2).")
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gpu")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--layers", default="3,11")
    g.add_argument("--n_draws", type=int, default=48)
    g.add_argument("--data_offset", type=int, default=300_000)
    g.add_argument("--acc_out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--acc", required=True, help="on=<pt>,off=<pt>")
    s.add_argument("--out", required=True)
    m = sub.add_parser("summarize")
    m.add_argument("--json", required=True)
    m.add_argument("--logs", default="")
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "summarize":
        summarize(a)
    elif a.cmd == "gpu":
        a.acc_in, a.no_score, a.summarize, a.out = "", True, "", None
        gpu(a)
    else:
        score(a)


if __name__ == "__main__":
    main()
