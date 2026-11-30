"""Applied d-side metrics of the oi tracker's rules (reader now in `lora_playground/applied_metric.py`, re-exported here).

For one pair side (A: rows of A, r x d_in; B: rows of Bᵀ, r x d_out) the step (`_cw_apply_grouped`, non-fold branch,
precond one-sided so the r-side whitener is the identity) forms, per rule R:
    z = m · diag(Dinv) · X,   W = msign(z) · X · diag(Dinv)        (row form; B side is the transpose)
    X    = I + U (λ^-1/2 - 1) Uᵀ,  U = the rule's STORED tracked U (fp32/bf16, used as-is, not re-orthonormalized),
           λ = K / ℓ  (`_lowrank_group`, lowrank_track branch; `_dside_kpow` at power 1),
    Dinv = the rule's `_rdinv_side`: Φ (diag rule) uses its own oiD^-1/2 once oiD is set (max > 0), else, and for
           the candidate (no diag), `_rdinv(q)` = ((q + δ q_max)/q_max)^-1/2 (variant "A"), q = pair_state Q (A side)
           or P (B side), δ = the run's final --rdinv_delta / --precond_delta.
So the linearized step is W = m S Sᵀ with S = diag(Dinv) X, and the applied metric is Y = S Sᵀ = Dinv X² Dinv.

Rules:
  "main"   : the rule the step reads (state keys lroi*); its options from the checkpoint (diag iff lroiD_* present).
  "shadow" : lowrank_track_shadow (keys lrshoi*), options from optim.py OI_SHADOW_RULES by the same diag test.
  "phi" / "cand": whichever of main / shadow is the Φ (diag) / candidate (no diag, rebase) rule.
  "hybrid_cand": the OLD construction (results/t_vs_gn/jfun.metric "cand"): Φ's (U, K, ℓ) with the candidate's
           Dinv swapped in. Kept only to quantify the old error.
  "I", "qinv" (Y = diag(Dc)^-1): references.

usage: python results/common/states.py selftest <ckpt dir> [pair idx ...]     (CPU, fp64 reference)
"""
import json
import os
import sys
from types import SimpleNamespace

import torch

# The reader moved to the package; this module re-exports it for the results scripts that import `states`.
from lora_playground.applied_metric import (ORDER, Checkpoint, S_of, X_of, Y_of, Yinv_of, pair_index, rdinv,  # noqa: F401
                                            rows, run_delta, side)


# ── self-test ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _reference_direction(ck, idx, rule):
    """The optimizer's own code path on the stored momentum, fp32 (optim.py `_cw_apply_grouped` non-fold branch,
    as `_oi_ds_shadow_dir` mirrors it): Qw = `_rdinv_side` (rule's own oiD under diag), lr = (U, λ - 1, λ^-1/2 - 1),
    z = `_lowrank_isqrt`(m · Qw), (oA, oB) = msign_gram_shared (PolarExpress, ns 6, fp32), W = `_lowrank_isqrt`(o) · Qw."""
    from lora_playground.optim import CurvatureWhitenLoRA, LowRankCurvatureWhitenLoRA, msign_gram_shared
    st = ck.ps[idx]
    pre, diag = ck.prefix(rule)
    ns = SimpleNamespace(rdinv_variant="A", delta=ck.delta, rdinv_delta=None)
    Q, P = st["Q"].float(), st["P"].float()
    lr, Dw = {}, {}
    for s, x in (("A", Q), ("B", P)):
        U = st[f"{pre}oiU_{s}"].float()
        lam = st[f"{pre}oiK_{s}"] / st[f"{pre}oil_{s}"]
        lr[s] = (U.unsqueeze(0), (lam - 1.0).unsqueeze(0), lam.rsqrt().unsqueeze(0))
        lr[s] = (lr[s][0], lr[s][1], lr[s][2] - 1.0)
        out = CurvatureWhitenLoRA._rdinv(ns, x.unsqueeze(0))
        if diag:
            Do = st[f"{pre}oiD_{s}"].float().unsqueeze(0)
            out = torch.where(Do.amax(-1, keepdim=True) > 0, Do.clamp_min(1e-30).rsqrt(), out)
        Dw[s] = out
    mA, mB = st["m_A"].float().unsqueeze(0), st["m_B"].float().unsqueeze(0)
    iso = LowRankCurvatureWhitenLoRA._lowrank_isqrt
    zA = iso(lr, "A", mA * Dw["A"].unsqueeze(1))
    zB = iso(lr, "B", mB * Dw["B"].unsqueeze(-1))
    oA, oB = msign_gram_shared((zA, zB), 6, "fp32", 1e-8)
    WA = iso(lr, "A", oA) * Dw["A"].unsqueeze(1)
    WB = iso(lr, "B", oB) * Dw["B"].unsqueeze(-1)
    return WA[0].double(), WB[0].double().T          # both as rows (r x d)


def _polar(z):
    Uz, _, Vh = torch.linalg.svd(z, full_matrices=False)
    return Uz @ Vh


def selftest(ck, idx, rule="main", builder_rule=None):
    """Builder direction from Y alone: S_sym = Y^1/2 (symmetric, fp64), W = msign(m S_sym) S_sym (msign(z O) Oᵀ is
    O-invariant, so this equals the step's W iff Y = S Sᵀ is the applied metric). Two msigns: exact (SVD) and the
    step's PolarExpress (to separate metric error from msign approximation)."""
    from lora_playground.optim import msign_gram_shared
    WA_ref, WB_ref = _reference_direction(ck, idx, rule)
    st = ck.ps[idx]
    out = {}
    for s, m, Wref in (("A", st["m_A"].double(), WA_ref), ("B", st["m_B"].double().T, WB_ref)):
        f = side(ck, idx, s, builder_rule or rule)
        Y = Y_of(f)
        e, V = torch.linalg.eigh(0.5 * (Y + Y.T))
        Ssym = (V * e.clamp_min(0).sqrt()) @ V.T
        z = m @ Ssym
        W_ex = _polar(z) @ Ssym
        (o_pe,) = msign_gram_shared((z.float().unsqueeze(0),), 6, "fp32", 1e-8)
        W_pe = o_pe[0].double() @ Ssym
        nrm = lambda W: W / W.norm()
        out[s] = {"rel_err_polarexpress": (nrm(W_pe) - nrm(Wref)).norm().item(),
                  "rel_err_exact_msign": (nrm(W_ex) - nrm(Wref)).norm().item(),
                  "cos_exact": (nrm(W_ex) * nrm(Wref)).sum().item(),
                  "Y_cond": (e.max() / e.clamp_min(1e-300).min()).item(),
                  "U_orth_err": (((f["U"].T @ f["U"]) - torch.eye(f["U"].shape[1], dtype=torch.float64)).abs().max().item()
                                 if f["U"] is not None else 0.0)}
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "selftest":
        torch.set_num_threads(int(os.environ.get("NT", "16")))
        ck = Checkpoint(sys.argv[2])
        idxs = [int(x) for x in sys.argv[3:]] or [7 * 3 + 0]
        res = {"ckpt": ck.path, "step": ck.step, "delta": ck.delta, "main": ck.name_of("main"),
               "shadow": ck.name_of("shadow") if ck.has_shadow else None, "pairs": {}}
        ok = True
        for i in idxs:
            for rule in ("main",) + (("shadow",) if ck.has_shadow else ()):
                r = selftest(ck, i, rule)
                res["pairs"][f"{i}:{rule}"] = r
                for s, v in r.items():
                    ok &= v["rel_err_polarexpress"] < 0.01
                    print(f"pair {i} rule {rule}({ck.name_of(rule)}) side {s}: rel err (PolarExpress both) "
                          f"{v['rel_err_polarexpress']:.2e}, (exact msign vs step) {v['rel_err_exact_msign']:.2e}, "
                          f"cos {v['cos_exact']:.6f}, U orth err {v['U_orth_err']:.1e}", flush=True)
        neg = {}
        for brule in ("hybrid_cand", "shadow", "qinv"):     # negative controls: a wrong Y must fail the test
            r = selftest(ck, idxs[0], "main", builder_rule=brule)
            neg[brule] = {k: v["rel_err_polarexpress"] for k, v in r.items()}
            print(f"negative control: builder {brule} vs step's main direction: rel err "
                  + " ".join(f"{k} {v:.2e}" for k, v in neg[brule].items()), flush=True)
        res["negative_controls"] = neg
        res["pass"] = bool(ok) and all(v > 0.01 for n in neg.values() for v in n.values())
        print("SELFTEST", "PASS" if ok else "FAIL", "(criterion: PolarExpress-matched rel err < 1% on every side)")
        os.makedirs("/mnt/home/nghosh/lora/results/reaudit", exist_ok=True)
        json.dump(res, open(f"/mnt/home/nghosh/lora/results/reaudit/selftest_step{ck.step}.json", "w"), indent=1)
