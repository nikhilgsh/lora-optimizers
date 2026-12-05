"""Nystrom baseline rescored with the damping / calibration options the structured models had.

Every structured model of the d-side structure studies (mlp_wide_structure, mlp_dweight, downA_structure) was scored
as the better ON THE FIT-HALF TRUTH of
    D = corr_cal(X, diag T̃_fit)   (X's correlations, the fit truth's diagonal)
    R = damp(X, δ) = X/λ_max + δI  (structure_kl.damp)
while the Nystrom baseline 'nys' (metric_vs_truth.used_dense of the checkpoint's stored D, U, K) was scored as stored.
Here 'nys' gets the same choice. Variants per (layer, fold): as_is, D, R, each scored KL(T̃‖cM) at the best c
(head_tail.kl_best_scale) on the fit half and on the score half; pick_DR = the better of D/R on the fit half (the
structured models' rule), pick3 = the best of as_is/D/R on the fit half. In-sample tables (closed fractions) score the
three variants on the one merged truth.

Subcommands (GPU; inputs on ceph, outputs under results/damping_rescore/):
  ho      two-fold held-out up_B / down_A rescore on dside blocks (TABLE D/F of qwen_robustness; downA L3/L11)
  q2own   down_A L15 on the q2 gathers' own truth (downA_structure q2, own_truth)
  depth   up_B L0-L15 on the gather_depth blocks (fit d0-d2, score d3-d5; results/mlp_dweight TABLE A/B/U)
  closed  in-sample KL of nys / nys_R / nys_D / diagT per module and side on the merged dside truth
          (qwen_robustness TABLE A/A2; dside_kl_fit step-1125 diag -> Nystrom calibration)
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from head_tail import kl_best_scale  # noqa: E402
from metric_vs_truth import used_dense  # noqa: E402
from mlp_wide_structure import corr_cal, load_acc, truth, truth_block  # noqa: E402
from structure_kl import damp, logdet  # noqa: E402

OUT = "results/damping_rescore"
MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def variants(N, Tf_diag, delta, delta_score=None):
    N = 0.5 * (N + N.T)
    v = {"as_is": lambda: N, "D": lambda: corr_cal(N, Tf_diag), "R": lambda: damp(N, delta)}
    if delta_score is not None and delta_score != delta:
        v["R_s"] = lambda: damp(N, delta_score)       # R at the score's truth damping
    return v


def safe_kl(T, M, ld):
    try:
        return kl_best_scale(T, M, ld)
    except torch.linalg.LinAlgError:
        return float("inf")


def heldout(N, Tf, Ts, delta, delta_score=None):
    """Tf, Ts damped. Returns {variant: {fit, score}}, pick_DR, pick3 and the score KL of each pick."""
    ldf, lds = logdet(Tf), logdet(Ts)
    kl = {}
    for h, f in variants(N, Tf.diagonal(), delta, delta_score).items():
        M = f()
        kl[h] = dict(fit=safe_kl(Tf, M, ldf), score=safe_kl(Ts, M, lds))
        del M
    kl["Tfit"] = dict(fit=0.0, score=safe_kl(Ts, Tf, lds))
    kl["diagTfit"] = dict(fit=safe_kl(Tf, torch.diag(Tf.diagonal()), ldf), score=safe_kl(Ts, torch.diag(Tf.diagonal()), lds))
    pdr = min(("D", "R"), key=lambda h: kl[h]["fit"])
    p3 = min((h for h in kl if h not in ("Tfit", "diagTfit")), key=lambda h: kl[h]["fit"])
    return dict(kl=kl, pick_DR=pdr, pick3=p3, kl_DR=kl[pdr]["score"], kl_3=kl[p3]["score"], kl_as_is=kl["as_is"]["score"])


def dev_():
    return torch.device("cuda")


def cmd_ho(a):
    """Two folds on dside blocks: fold f fits on block f (blocks sorted by data_start), scores on the other."""
    dev = dev_()
    pays, meta = load_acc(a.acc)
    pays.sort(key=lambda p: p["meta"]["data_start"])
    delta = meta["delta"]
    pair = {(L, m): int(i) for i, (L, m) in meta["names"].items()}
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        i = pair[(L, a.mod)]
        N = used_dense(*(None if x is None else x.to(dev).double() for x in pays[0]["used"][f"{i}|{a.side}"]))
        ds = a.delta_score or delta
        Tb = [damp(truth_block(p, i, a.side, dev), ds) for p in pays]
        for pf in (0, 1):
            t0 = time.time()
            r = heldout(N, Tb[pf], Tb[1 - pf], delta, ds)
            r.update(layer=L, fold=pf, delta_score=ds, fit_block=pf, score_block=1 - pf, sec=round(time.time() - t0, 1))
            rows.append(r)
            print(json.dumps(r), flush=True)
        del Tb, N
        torch.cuda.empty_cache()
    json.dump(dict(args={k: v for k, v in vars(a).items() if k != "f"}, delta=delta, rows=rows), open(a.out, "w"), indent=1)


def cmd_q2own(a):
    """down_A on the q2 gathers' own truth (downA_structure score --own_truth; downA_nys_damp.py L15 branch)."""
    from dside_kl_fit import ustat_T
    dev = dev_()
    L = a.layer
    gp = [torch.load(f"{a.gdir}/q2_gather_L{L}_f{f}.pt", weights_only=False, mmap=True) for f in "AB"]
    N = used_dense(*(x.to(dev).double() for x in gp[0]["extra"]["used_down_A"]))
    delta = gp[0]["meta"]["delta"]
    ds = a.delta_score or delta
    Tof = lambda p: damp(ustat_T(p["acc"]["H"].to(dev).double(), p["acc"]["S"].to(dev).double(), p["acc"]["M"],
                                 p["meta"]["accum"], p["meta"]["lora_r"]), ds)
    Tb = [Tof(p) for p in gp]
    rows = []
    for pf in (0, 1):
        r = heldout(N, Tb[pf], Tb[1 - pf], delta, ds)
        r.update(layer=L, fold=pf, delta_score=ds)
        if a.orcs:      # rank-k oracles of the fit-half truth (downA_q4 orc{k} = lowrank(T̃_fit, k)), with the D/R options
            r["orc"] = {}
            Tf = Tb[pf]                        # structure_kl.lowrank(Tf, k), one eigh shared across k
            dvec = Tf.diagonal(); sq = dvec.rsqrt(); h = dvec.sqrt()
            lam, V = torch.linalg.eigh(sq.unsqueeze(1) * Tf * sq.unsqueeze(0))
            lam = lam.clamp_min(1e-12); g = lam.log().mean().exp(); ln = lam / g
            order = torch.argsort(ln - 1 - ln.log(), descending=True)
            eye = torch.eye(Tf.shape[0], device=Tf.device, dtype=Tf.dtype)
            for k in [int(x) for x in a.orcs.split(",")]:
                idx = order[:k]; Vk = V[:, idx]
                Mk = g * h.unsqueeze(1) * (eye + (Vk * (ln[idx] - 1)) @ Vk.T) * h.unsqueeze(0)
                o = heldout(Mk, Tb[pf], Tb[1 - pf], delta, ds)
                del Mk
                r["orc"][k] = dict(kl={h: v for h, v in o["kl"].items() if h not in ("Tfit", "diagTfit")},
                                   pick_DR=o["pick_DR"], kl_DR=o["kl_DR"], kl_as_is=o["kl_as_is"])
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump(dict(args={k: v for k, v in vars(a).items() if k != "f"}, delta=delta, rows=rows), open(a.out, "w"), indent=1)


def cmd_depth(a):
    """up_B per layer: fit = depth_d0-d2, score = depth_d3-d5 (mlp_dweight.cmd_score), nys = w0 used_up_proj_B."""
    from mlp_wide_structure import _depth_T
    dev = dev_()
    fit = [torch.load(f"{a.gdir}/depth_d{i}_step1125.pt", weights_only=False, mmap=True) for i in (0, 1, 2)]
    sco = [torch.load(f"{a.gdir}/depth_d{i}_step1125.pt", weights_only=False, mmap=True) for i in (3, 4, 5)]
    w0 = next(b for b in fit + sco if b["extra"])["extra"]
    delta = fit[0]["meta"]["delta"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        t0 = time.time()
        ds = a.delta_score or delta
        Tf = damp(_depth_T(fit, L, dev)[0], ds)
        Ts = damp(_depth_T(sco, L, dev)[0], ds)
        N = used_dense(*(x.to(dev).double() for x in w0[f"{L}|used_up_proj_B"]))
        r = heldout(N, Tf, Ts, delta, ds)
        r.update(layer=L, delta_score=ds, sec=round(time.time() - t0, 1))
        rows.append(r)
        print(json.dumps(r), flush=True)
        del Tf, Ts, N
        torch.cuda.empty_cache()
    json.dump(dict(args={k: v for k, v in vars(a).items() if k != "f"}, delta=delta, rows=rows), open(a.out, "w"), indent=1)


def cmd_closed(a):
    """In-sample on the merged truth T̃ (dside_kl_fit.score_side): KL of nys, nys_R = damp(nys), nys_D = corr_cal(nys,
    diag T̃) and diagT, per module/side of the given layers."""
    dev = dev_()
    pays, meta = load_acc(a.acc)
    delta = meta["delta"]
    pair = {(L, m): int(i) for i, (L, m) in meta["names"].items()}
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        for m in MODS:
            i = pair[(L, m)]
            for s in "AB":
                t0 = time.time()
                Tt = damp(truth(pays, meta, i, s, dev), delta)
                ld = logdet(Tt)
                N = used_dense(*(None if x is None else x.to(dev).double() for x in pays[0]["used"][f"{i}|{s}"]))
                kl = {h: safe_kl(Tt, f(), ld) for h, f in variants(N, Tt.diagonal(), delta).items()}
                kl["diagT"] = safe_kl(Tt, torch.diag(Tt.diagonal()), ld)
                r = dict(layer=L, module=m, side=s, d=Tt.shape[0], kl=kl, sec=round(time.time() - t0, 1))
                rows.append(r)
                print(json.dumps(r), flush=True)
                del Tt, N
                torch.cuda.empty_cache()
    json.dump(dict(args={k: v for k, v in vars(a).items() if k != "f"}, delta=delta, M=meta["M"], rows=rows), open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("ho"); p.add_argument("--acc", required=True); p.add_argument("--layers", required=True)
    p.add_argument("--mod", required=True); p.add_argument("--side", required=True); p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_ho)
    p = sp.add_parser("q2own"); p.add_argument("--gdir", default="/mnt/ceph/users/nghosh/downA_structure")
    p.add_argument("--layer", type=int, default=15); p.add_argument("--out", required=True)
    p.add_argument("--orcs", default="", help="comma list of k: also score lowrank(T̃_fit, k)"); p.set_defaults(f=cmd_q2own)
    p = sp.add_parser("depth"); p.add_argument("--gdir", default="/mnt/ceph/users/nghosh/mlp_wide_structure")
    p.add_argument("--layers", default=",".join(str(x) for x in range(16))); p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_depth)
    p = sp.add_parser("closed"); p.add_argument("--acc", required=True); p.add_argument("--layers", required=True)
    p.add_argument("--out", required=True); p.set_defaults(f=cmd_closed)
    for q in sp.choices.values():
        q.add_argument("--delta_score", type=float, default=None, help="truth damping (default: the run's δ)")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    a.f(a)


if __name__ == "__main__":
    main()
