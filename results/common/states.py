"""Applied d-side metrics of the oi tracker's rules, read from a checkpoint exactly as optim.py applies them.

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
import re
import shlex
import sys
from types import SimpleNamespace

import torch

from lora_playground.checkpoint import read_checkpoint

ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]   # pair index = 7 L + ORDER


def pair_index(name):
    L = int(re.search(r"layers\.(\d+)", name).group(1))
    return 7 * L + ORDER.index(name.split(".")[-1])


def run_delta(meta):
    """The δ `_rdinv` uses: last --rdinv_delta if given, else last --precond_delta (argparse: last occurrence wins)."""
    toks = shlex.split(meta["cfg_snapshot"]["command"])
    def last(flag):
        v = [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == flag]
        return float(v[-1]) if v else None
    d = last("--rdinv_delta")
    return d if d is not None else (last("--precond_delta") if last("--precond_delta") is not None else 1e-6)


class Checkpoint:
    def __init__(self, path, adapter=False):
        ck = read_checkpoint(path, adapter_in_memory=adapter) if adapter else read_checkpoint(path)
        self.path, self.meta, self.step = path, ck["meta"], int(ck["meta"]["step"])
        self.ps = ck["payload"]["pair_state"]
        self.adapter = ck.get("adapter") if adapter else None
        self.delta = run_delta(self.meta)
        st = self.ps[0]
        self.main_diag = "lroiD_A" in st
        self.has_shadow = "lrshoiU_A" in st
        self.shadow_diag = "lrshoiD_A" in st
        if self.has_shadow:
            assert self.main_diag != self.shadow_diag, "main and shadow are the same rule"

    def prefix(self, rule):
        """State-key prefix and diag flag of a named rule."""
        if rule == "main":
            return "lr", self.main_diag
        if rule == "shadow":
            assert self.has_shadow
            return "lrsh", self.shadow_diag
        if rule in ("phi", "cand"):
            want = rule == "phi"
            if self.main_diag == want:
                return "lr", self.main_diag
            assert self.has_shadow and self.shadow_diag == want, f"no {rule} rule in {self.path}"
            return "lrsh", self.shadow_diag
        raise KeyError(rule)

    def name_of(self, rule):
        if rule in ("main", "shadow"):
            return "phi" if self.prefix(rule)[1] else "cand"
        return rule


def rdinv(q, delta):
    """optim.py `_rdinv`, variant "A"."""
    xmax = q.amax(-1, keepdim=True)
    out = ((q + delta * xmax) / xmax.clamp_min(1e-30)).rsqrt()
    return torch.where(xmax < 1e-30, torch.ones_like(out), out)


def side(ck, idx, s, rule, dev="cpu", dtype=torch.float64):
    """Per-side factors of the applied metric for `rule`: dict(Dinv (d,), U (d, k) stored, K (k,), l (), lam (k,),
    D = Dinv^-2, rule = resolved name). For "I" / "qinv" U is None."""
    st = ck.ps[idx]
    q = st["Q" if s == "A" else "P"].to(dev, dtype)
    dc_inv = rdinv(q, ck.delta)
    if rule in ("I", "qinv"):
        d = q.shape[0]
        Dinv = torch.ones(d, dtype=dtype, device=dev) if rule == "I" else dc_inv
        return {"Dinv": Dinv, "D": Dinv.pow(-2), "U": None, "rule": rule}
    if rule == "hybrid_cand":
        pre, _ = ck.prefix("phi")
        Dinv = dc_inv
    else:
        pre, diag = ck.prefix(rule)
        Dinv = dc_inv
        if diag:
            Do = st[f"{pre}oiD_{s}"].to(dev, dtype)
            if Do.amax() > 0:
                Dinv = Do.clamp_min(1e-30).rsqrt()
    U = st[f"{pre}oiU_{s}"].float().to(dev, dtype)       # `_oi_U`: the stored tensor promoted (fp32 / bf16 storage)
    K, l = st[f"{pre}oiK_{s}"].to(dev, dtype), st[f"{pre}oil_{s}"].to(dev, dtype)
    return {"Dinv": Dinv, "D": Dinv.pow(-2), "U": U, "K": K, "l": l, "lam": K / l, "rule": ck.name_of(rule)
            if rule != "hybrid_cand" else rule}


def X_of(f):
    """X = I + U (λ^-1/2 - 1) Uᵀ (d x d)."""
    d = f["Dinv"].shape[0]
    I = torch.eye(d, dtype=f["Dinv"].dtype, device=f["Dinv"].device)
    if f["U"] is None:
        return I
    return I + (f["U"] * (f["lam"].rsqrt() - 1.0)) @ f["U"].T


def S_of(f):
    """S = diag(Dinv) X: the step's row whitener (Y = S Sᵀ)."""
    return f["Dinv"][:, None] * X_of(f)


def Y_of(f):
    S = S_of(f)
    return S @ S.T


def Yinv_of(f):
    """Y^-1 = D^1/2 X^-2 D^1/2 (exact X^-1 by solve; X is near I + rank-k)."""
    X = X_of(f)
    Xi = torch.linalg.inv(X)
    Dh = f["Dinv"].reciprocal()
    return Dh[:, None] * (Xi.T @ Xi) * Dh[None, :]


def rows(ck_adapter, name, s):
    """Rows of the factor: A (r x d_in) or Bᵀ (r x d_out), from an adapter state dict."""
    for k, v in ck_adapter.items():
        if k.endswith(f"{name}.lora_A.weight"):
            A = v.double()
            B = ck_adapter[k.replace("lora_A", "lora_B")].double()
            return A if s == "A" else B.T
    raise KeyError(name)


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
