"""One-step upper bound on the gain from ANY r-side (r x r) transform of the optimizer's own LoRA step, against a d-side
diagonal (and rank-k + diagonal) control, under a K-FAC model of the merged-weight curvature.

Per adapted module (s = scaling, A: r x d_in, B: d_out x r, W = s B A), with the optimizer's own factor step direction
D_A, D_B (the step the optimizer takes from the checkpoint state with a zero new gradient is -c (D_A, D_B)):
    U = s (B P_A + P_B A),    dec(U) = <g_A, P_A> + <g_B, P_B> - 1/2 s^2 tr(H (B P_A + P_B A) Sx (.)^T)
(dA = -P_A, dB = -P_B, first order in the step). g = held-out true-label gradient of the mean CE per target token;
K-FAC: Hessian(W) ~ Sx (x) H with Sx = sum_t x xᵀ / n_pos, H = sum_t δ δᵀ / n_tgt (δ from SAMPLED labels, Fisher/GN).
Families (each is linear in its parameters, so max dec = 1/2 bᵀ K⁻¹ b):
    (a) scalar   P_A = c D_A,          P_B = c D_B
    (b) r-side   P_A = X D_A,          P_B = D_B Y              X, Y in R^{r x r} (PCG, block-Kronecker preconditioner)
    (c) d-diag   P_A = D_A diag(x),    P_B = diag(y) D_B         x in R^{d_in}, y in R^{d_out} (dense Cholesky)
    (c+) d-diag + rank-k: P_A = D_A (diag(x) + Ea Z Eaᵀ), P_B = (diag(y) + Eb Z' Ebᵀ) D_B, Ea/Eb = top-k eigvecs of Sx/H
Every d-side basis element is a rank-1 U_i = u_i v_iᵀ, so K = s^2 (Uᵀ H U) ∘ (Vᵀ Sx V) exactly.
Fits: in-sample (all contexts) and held-out (fit on even contexts, score on odd, and vice versa).

Usage: python scripts/diag/rside_oracle.py --ckpt label=/path/ckpt_stepN [...] --out_dir results/rside_oracle
"""
import argparse
import json
import math
import os
import shlex
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk

from lora_playground.branch_curv_est import KFACFactors, sample_labels
from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
from lora_playground.data import PackingCollator, pack_documents
from lora_playground.third_party.dimuon import _conditioner, _polar_express
from lora_playground.utils import collect_lora_pairs_named

TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
F64 = torch.float64


def run_args(ckpt):
    from lora_playground.train import make_parser
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    a = make_parser().parse_args(shlex.split(cmd)[1:])
    a.compile = False
    a.checkpoint_dir = a.resume_from = None
    return a, cmd


class FullKFAC(KFACFactors):
    """Full-size Grams per module and per half h: Sx[h][i] = sum x xᵀ (valid positions), H[h][i] = sum δ δᵀ from the
    sampled-label backward only (`cur == 'sampled'`). fp32 accumulators."""

    def __init__(self, bare_model, names):
        super().__init__(bare_model, names)
        n = len(names)
        self.Sx = [[None] * n, [None] * n]
        self.H = [[None] * n, [None] * n]
        self.h, self.cur, self.valid = 0, None, None

    @staticmethod
    def _acc(lst, i, v, valid):
        v = v.detach().reshape(-1, v.shape[-1])[valid].float()
        if lst[i] is None:
            lst[i] = v.T @ v
        else:
            lst[i].addmm_(v.T, v)

    def attach(self):
        for i, m in enumerate(self.mods):
            def fwd(mod, inp, out, i=i):
                self._acc(self.Sx[self.h], i, inp[0], self.valid)
                if out.requires_grad:
                    def bwd(g, i=i):
                        if self.cur == "sampled":
                            self._acc(self.H[self.h], i, g, self.valid)
                    out.register_hook(bwd)
            self.handles.append(m.register_forward_hook(fwd))


def cosv(a, b):
    return ((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-300)).item()


# ── K-FAC one-step oracles ─────────────────────────────────────────────────────────────────────────────────────────

def rr_blocks(A, B, DA, DB, Sx, H):
    """r x r blocks (no s²): Hbb = BᵀHB, Hdb = D_BᵀHB, Hdd = D_BᵀHD_B, Saa = A Sx Aᵀ, Sda = D_A Sx Aᵀ, Sdd = D_A Sx D_Aᵀ."""
    HB = H @ torch.cat([B, DB], 1)
    SA = Sx @ torch.cat([A.T, DA.T], 1)
    r = A.shape[0]
    return dict(Hbb=B.T @ HB[:, :r], Hdb=DB.T @ HB[:, :r], Hdd=DB.T @ HB[:, r:],
                Saa=A @ SA[:, :r], Sda=DA @ SA[:, :r], Sdd=DA @ SA[:, r:])


def sym(X):
    return 0.5 * (X + X.T)


def scalar_fit(b, q):
    """max_c c b - c²/2 q -> c = b/q."""
    return b / q


def scalar_terms(blk, gA, gB, DA, DB, s):
    b = ((gA * DA).sum() + (gB * DB).sum()).item()
    q = s * s * ((blk["Hbb"] * blk["Sdd"]).sum() + 2 * torch.trace(blk["Hdb"] @ blk["Sda"])
                 + (blk["Hdd"] * blk["Saa"]).sum()).item()
    return b, q


class RSide:
    """K(X, Y) = s²[(Hbb X Sdd + Hdbᵀ Y Sdaᵀ), (Hdb X Sda + Hdd Y Saa)], b = (g_A D_Aᵀ, D_Bᵀ g_B)."""

    def __init__(self, blk, s, ridge=1e-10):
        self.b = blk
        self.s2 = s * s
        self.pre = {}
        for side, (L, R) in (("X", ("Hbb", "Sdd")), ("Y", ("Hdd", "Saa"))):
            el, El = torch.linalg.eigh(sym(blk[L]))
            er, Er = torch.linalg.eigh(sym(blk[R]))
            el = el.clamp_min(0) + ridge * el.max()
            er = er.clamp_min(0) + ridge * er.max()
            self.pre[side] = (El, Er, self.s2 * el[:, None] * er[None, :])
        # ridge on the operator itself (tiny, relative to the preconditioner's scale) keeps it SPD
        self.lam = ridge * max(self.pre["X"][2].max().item(), self.pre["Y"][2].max().item())

        b = blk
        r = b["Hbb"].shape[0]
        # mean diagonal of the operator: the scale the ridge grid is relative to
        self.kscale = self.s2 * (torch.trace(b["Hbb"]) * torch.trace(b["Sdd"])
                                 + torch.trace(b["Hdd"]) * torch.trace(b["Saa"])).item() / (2 * r * r)
        self.extra = 0.0

    def K(self, X, Y):
        b = self.b
        lam = self.lam + self.extra
        KX = self.s2 * (b["Hbb"] @ X @ b["Sdd"] + b["Hdb"].T @ Y @ b["Sda"].T) + lam * X
        KY = self.s2 * (b["Hdb"] @ X @ b["Sda"] + b["Hdd"] @ Y @ b["Saa"]) + lam * Y
        return KX, KY

    def M(self, RX, RY):
        out = []
        for side, R in (("X", RX), ("Y", RY)):
            El, Er, den = self.pre[side]
            out.append(El @ ((El.T @ R @ Er) / (den + self.extra)) @ Er.T)
        return out

    def solve(self, bX, bY, tol=1e-9, maxit=3000, extra=0.0):
        self.extra = extra
        X, Y = torch.zeros_like(bX), torch.zeros_like(bY)
        rX, rY = bX.clone(), bY.clone()
        zX, zY = self.M(rX, rY)
        pX, pY = zX.clone(), zY.clone()
        rz = (rX * zX).sum() + (rY * zY).sum()
        bn = math.sqrt(((bX * bX).sum() + (bY * bY).sum()).item())
        it = 0
        for it in range(1, maxit + 1):
            KX, KY = self.K(pX, pY)
            alpha = rz / ((pX * KX).sum() + (pY * KY).sum())
            X.add_(alpha * pX); Y.add_(alpha * pY)
            rX.sub_(alpha * KX); rY.sub_(alpha * KY)
            rn = math.sqrt(((rX * rX).sum() + (rY * rY).sum()).item())
            if rn <= tol * bn:
                break
            zX, zY = self.M(rX, rY)
            rz_new = (rX * zX).sum() + (rY * zY).sum()
            beta = rz_new / rz
            rz = rz_new
            pX = zX + beta * pX; pY = zY + beta * pY
        return X, Y, it, rn / max(bn, 1e-300)

    def parts(self, X, Y, bX, bY):
        """(b·z, zᵀKz) without any ridge."""
        b = self.b
        q = self.s2 * ((b["Hbb"] @ X @ b["Sdd"] * X).sum() + 2 * (b["Hdb"] @ X @ b["Sda"] * Y).sum()
                       + (b["Hdd"] @ Y @ b["Saa"] * Y).sum())
        return ((bX * X).sum() + (bY * Y).sum()).item(), q.item()

    def value(self, X, Y, bX, bY):
        """b·z - 1/2 zᵀKz (without the ridge)."""
        lin, q = self.parts(X, Y, bX, bY)
        return lin - 0.5 * q


def dside_bases(A, B, DA, DB, Ea, Eb):
    """u_i, v_i (U_i = u_i v_iᵀ, without s) for params [x (d_in), y (d_out), Z (k²), Z' (k²)]; Ea/Eb may be None."""
    d_out, d_in = B.shape[0], A.shape[1]
    P1 = B @ DA                                    # d_out x d_in
    P2 = DB @ A                                    # d_out x d_in
    U = [P1, torch.eye(d_out, dtype=F64, device=A.device)]
    V = [torch.eye(d_in, dtype=F64, device=A.device), P2.T]
    if Ea is not None:
        k = Ea.shape[1]
        Fz = P1 @ Ea                               # B D_A Ea, d_out x k
        U.append(Fz.repeat_interleave(k, 1)); V.append(Ea.repeat(1, k))          # (a, b) -> a k + b
        Gz = Eb.T @ P2                             # Ebᵀ D_B A, k x d_in
        U.append(Eb.repeat_interleave(k, 1)); V.append(Gz.T.repeat(1, k))
    return torch.cat(U, 1), torch.cat(V, 1)


def dside_lin(gA, gB, DA, DB, Ea, Eb):
    b = [(gA * DA).sum(0), (gB * DB).sum(1)]
    if Ea is not None:
        b.append(((DA @ Ea).T @ gA @ Ea).reshape(-1))
        b.append((Eb.T @ gB @ DB.T @ Eb).reshape(-1))
    return torch.cat(b)


def chol_solve(K, b, ridge=1e-10):
    n = K.shape[0]
    lam = ridge * K.diagonal().mean()
    for _ in range(6):
        L, info = torch.linalg.cholesky_ex(K + lam * torch.eye(n, dtype=K.dtype, device=K.device))
        if int(info) == 0:
            return torch.cholesky_solve(b[:, None], L)[:, 0], lam.item()
        lam = lam * 100
    raise RuntimeError("Cholesky failed")


def qval(theta, b, K):
    return (theta @ b - 0.5 * theta @ (K @ theta)).item()


RHO = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def rescaled(lin, quad):
    """max_{t >= 0} t lin - t²/2 quad: the fitted direction with its length re-chosen on the scored data."""
    return lin * lin / (2 * quad) if lin > 0 and quad > 0 else 0.0


def pair_oracle(A, B, DA, DB, s, data, k, Ea, Eb, keep=None):
    """data: {name: dict(gA, gB, Sx, H)} for name in all/h0/h1 (normalised). Returns per-fit decreases."""
    names = list(data)
    blk = {n: rr_blocks(A, B, DA, DB, data[n]["Sx"], data[n]["H"]) for n in names}
    out = {}
    # (a) scalar
    sc = {n: scalar_terms(blk[n], data[n]["gA"], data[n]["gB"], DA, DB, s) for n in names}
    # (b) r-side
    rs, rsb, rsol = {}, {}, {}
    for n in names:
        rs[n] = RSide(blk[n], s)
        rsb[n] = (data[n]["gA"] @ DA.T, DB.T @ data[n]["gB"])
    # (c) d-side
    U, V = dside_bases(A, B, DA, DB, Ea, Eb)
    nd = A.shape[1] + B.shape[0]
    Kd = {n: s * s * (U.T @ (data[n]["H"] @ U)) * (V.T @ (data[n]["Sx"] @ V)) for n in names}
    bd = {n: dside_lin(data[n]["gA"], data[n]["gB"], DA, DB, Ea, Eb) for n in names}
    fits = (("in", "all", "all"), ("ho01", "h0", "h1"), ("ho10", "h1", "h0"))
    for tag, fn, sn in fits:
        o = {}
        b, q = sc[fn]
        c = scalar_fit(b, q)
        bs, qs = sc[sn]
        o["dec_a"] = c * bs - 0.5 * c * c * qs
        o["c_a"] = c
        X, Y, it, rel = rs[fn].solve(*rsb[fn])
        o["dec_b"] = rs[sn].value(X, Y, *rsb[sn])
        o["cg_iters"], o["cg_relres"] = it, rel
        th, lam = chol_solve(Kd[fn][:nd, :nd], bd[fn][:nd])
        o["dec_c"] = qval(th, bd[sn][:nd], Kd[sn][:nd, :nd])
        if Ea is not None:
            thk, _ = chol_solve(Kd[fn], bd[fn])
            o["dec_ck"] = qval(thk, bd[sn], Kd[sn])
        if tag != "in":
            # regularised held-out: ridge rho * (mean diag of K) on the FIT half, step length re-chosen (t >= 0) on the
            # SCORED half; best rho over RHO (and the unregularised fit). Two scalars chosen on the scored half, the
            # same for every family (scalar family: only the length).
            o["dec_a_reg"] = rescaled(c * bs, c * c * qs)
            curves = {"b": [rescaled(*rs[sn].parts(X, Y, *rsb[sn]))], "c": [rescaled(th @ bd[sn][:nd],
                      th @ (Kd[sn][:nd, :nd] @ th))]}
            if Ea is not None:
                curves["ck"] = [rescaled(thk @ bd[sn], thk @ (Kd[sn] @ thk))]
            ks = Kd[fn].diagonal()
            for rho in RHO:
                Xr, Yr, _, _ = rs[fn].solve(*rsb[fn], extra=rho * rs[fn].kscale)
                curves["b"].append(rescaled(*rs[sn].parts(Xr, Yr, *rsb[sn])))
                thr, _ = chol_solve(Kd[fn][:nd, :nd] + rho * ks[:nd].mean() * torch.eye(nd, dtype=F64, device=ks.device),
                                    bd[fn][:nd])
                curves["c"].append(rescaled((thr @ bd[sn][:nd]).item(), (thr @ (Kd[sn][:nd, :nd] @ thr)).item()))
                if Ea is not None:
                    n_ = Kd[fn].shape[0]
                    thr, _ = chol_solve(Kd[fn] + rho * ks.mean() * torch.eye(n_, dtype=F64, device=ks.device), bd[fn])
                    curves["ck"].append(rescaled((thr @ bd[sn]).item(), (thr @ (Kd[sn] @ thr)).item()))
            rs[fn].extra = 0.0
            for fam, cv in curves.items():
                cv = [float(v) for v in cv]
                o[f"dec_{fam}_reg"] = max(cv)
                o[f"dec_{fam}_reg_curve"] = cv          # index 0 = unregularised, then RHO
        if tag == "in":
            # feasibility checks: (a) is inside both (b) and (c), so in-sample dec_b, dec_c >= dec_a
            o["dec_b_ge_a"] = o["dec_b"] >= o["dec_a"] * (1 - 1e-6) - 1e-30
            o["dec_c_ge_a"] = o["dec_c"] >= o["dec_a"] * (1 - 1e-6) - 1e-30
            # dec_b vs the A-only / B-only r-side split: share of the decrease carried by each side
            o["X_dev"] = (torch.linalg.norm(X - torch.trace(X) / X.shape[0] * torch.eye(X.shape[0], dtype=F64,
                          device=X.device)) / torch.linalg.norm(X)).item()
            o["Y_dev"] = (torch.linalg.norm(Y - torch.trace(Y) / Y.shape[0] * torch.eye(Y.shape[0], dtype=F64,
                          device=Y.device)) / torch.linalg.norm(Y)).item()
            if keep is not None:
                keep.update(X=X.float().cpu().numpy(), Y=Y.float().cpu().numpy(), xy=th.float().cpu().numpy())
        out[tag] = o
    return out


# ── main ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[], help="label=/path/to/ckpt_stepN (repeatable)")
    ap.add_argument("--n_ctx", type=int, default=0, help="0 = every packed slot of the eval split but the last")
    ap.add_argument("--cos_counts", default="16,64")
    ap.add_argument("--k", type=int, default=32, help="rank of the d-side rank-k + diagonal family (0 = off)")
    ap.add_argument("--max_pairs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--big_dir", default=None, help="per-matrix X, Y, (x, y) npz here")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer

    t0 = time.time()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ckpts = [c.split("=", 1) for c in a.ckpt]
    ra0, cmd0 = run_args(ckpts[0][1])
    for lb, p in ckpts:
        ra, _ = run_args(p)
        for k_ in ("model_name", "lora_r", "lora_alpha", "data_dir", "max_seq_length", "target_modules"):
            assert getattr(ra, k_) == getattr(ra0, k_), (lb, k_)
    peft, _, svd_rank = build_model(ra0, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    bare.float()        # fp32 forward/backward; base weights keep their bf16 values
    bare.eval()
    for p in bare.parameters():
        p.requires_grad_(False)
    trip = collect_lora_pairs_named(bare, "default")
    names = [nm for _, _, nm in trip]
    npair = len(trip) if a.max_pairs <= 0 else a.max_pairs
    types = [next(t for t in TYPES if f".{t}[" in nm) for nm in names]
    S = ra0.max_seq_length
    print(json.dumps({"event": "model", "pairs": len(trip), "sec": time.time() - t0}), flush=True)

    # held-out contexts: every eval-split document packed into S-token slots (last partial slot dropped)
    ev = load_from_disk(os.path.join(ra0.data_dir, "eval"))
    tok_pad = bare.config.pad_token_id if bare.config.pad_token_id is not None else 128001
    docs = [{"input_ids": list(ev[j]["input_ids"])[:S], "prompt_len": int(ev[j]["prompt_len"])} for j in range(len(ev))]
    slots = pack_documents(docs, S, tok_pad)
    slots = slots[:-1] if a.n_ctx <= 0 else slots[: a.n_ctx]          # drop the last (possibly partial) slot
    pc = PackingCollator(seq_length=S, mask_dtype=torch.float32)
    ctx = [{k_: v.to(dev) for k_, v in pc([sl]).items()} for sl in slots]
    valid = [torch.arange(S, device=dev) < sum(sl["doc_lens"]) for sl in slots]
    n_ctx = len(ctx)
    npos = [int(v.sum()) for v in valid]
    ntgt = [int((c["labels"][:, 1:] != -100).sum()) for c in ctx]
    cos_counts = [int(x) for x in a.cos_counts.split(",") if int(x) < n_ctx] + [n_ctx]
    print(json.dumps({"event": "contexts", "n_ctx": n_ctx, "docs": len(docs), "positions": sum(npos),
                      "target_tokens": sum(ntgt), "cos_counts": cos_counts}), flush=True)
    result = {"args": vars(a), "names": names[:npair], "types": types[:npair], "n_ctx": n_ctx,
              "positions": sum(npos), "target_tokens": sum(ntgt), "cos_counts": cos_counts, "ckpts": {}}

    for lb, path in ckpts:
        tc = time.time()
        ra, cmd = run_args(path)
        eff, _ = resolve_effective_optimizer(ra)
        opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
        ck = read_checkpoint(path, adapter_in_memory=True)
        meta = apply_checkpoint(ck, bare_model=bare, optimizer=opt)
        trip = collect_lora_pairs_named(bare, "default")
        assert [nm for _, _, nm in trip] == names
        params = [p for A, B, _ in trip for p in (A, B)]
        # stored momentum (for the vendored-direction check on DiMuon)
        pay = ck["payload"]
        mom = None
        if "pytorch_state" in pay and pay["pytorch_state"].get("state"):
            st = pay["pytorch_state"]["state"]
            if "momentum" in st.get(0, {}):
                mom = [st[j]["momentum"] for j in range(2 * npair)]
        # ---- the optimizer's own step from the checkpoint state, zero new gradient; then restore the factors
        P0 = [p.detach().clone() for p in params]
        for p in params:
            p.requires_grad_(True)
            p.grad = torch.zeros_like(p)
        ts = time.time()
        opt.step()
        t_step = time.time() - ts
        D, prec = [], []
        with torch.no_grad():
            for p, p0 in zip(params[: 2 * npair], P0[: 2 * npair]):
                d = (p0.double() - p.detach().double())
                D.append(d.float())
                prec.append((torch.finfo(torch.float32).eps * p0.double().norm() / d.norm().clamp_min(1e-300)).item())
            for p, p0 in zip(params, P0):
                p.copy_(p0)
                p.grad = None
        del P0
        n_nonfinite = sum(int(~torch.isfinite(d).all()) for d in D)
        n_zero = sum(int(d.norm() == 0) for d in D)
        assert n_nonfinite == 0 and n_zero == 0, (n_nonfinite, n_zero)
        chk = {}
        if mom is not None and eff in ("dimuon-lora", "dimuon-split-lora"):
            beta1 = float(ra.beta1)
            cs = []
            for j in range(min(2 * npair, 8)):
                old = mom[j].to(dev).float()[None]
                left, right = _conditioner(old, -1, 1e-4), _conditioner(old, -2, 1e-4)
                inner = left[..., :, None] * (beta1 * old) * right[..., None, :]
                d = (left[..., :, None] * _polar_express(inner, "fp16") * right[..., None, :])[0]
                cs.append(cosv(d.double(), D[j].double()))
            chk["cos_D_vs_vendored_from_momentum_first8"] = cs
        print(json.dumps({"event": "step_dir", "ckpt": lb, "optimizer": eff, "sec": t_step,
                          "rel_fp32_rounding_bound_max": max(prec), "check": chk}), flush=True)
        del opt
        torch.cuda.empty_cache()
        key0 = [k_ for k_ in ck["adapter"] if "layers.0.self_attn.q_proj.lora_A" in k_][0]
        assert torch.equal(trip[0][0].detach().cpu().to(ck["adapter"][key0].dtype), ck["adapter"][key0])

        # ---- passes: true-label gradient per half, sampled-label H and Sx per half (full size)
        for p in params:
            p.requires_grad_(True)
        G = [[torch.zeros_like(p, dtype=torch.float32) for p in params[: 2 * npair]] for _ in range(2)]
        kf = FullKFAC(bare, names[:npair])
        gen = torch.Generator(device=dev).manual_seed(a.seed)
        kf.attach()
        cos_rows = {}
        nh_pos, nh_tgt = [0, 0], [0, 0]
        tp = []
        for ci, (c, vmask) in enumerate(zip(ctx, valid)):
            torch.cuda.synchronize(); ta = time.time()
            h = ci % 2
            kf.h, kf.valid = h, vmask
            kw = {k_: v for k_, v in c.items() if k_ != "labels"}
            lg = bare(**kw).logits[:, :-1].float()
            m = c["labels"][:, 1:] != -100
            lg = lg[m]
            y = c["labels"][:, 1:][m]
            kf.cur = "true"
            gt = torch.autograd.grad(F.cross_entropy(lg, y, reduction="sum"), params[: 2 * npair], retain_graph=True)
            for acc, g in zip(G[h], gt):
                acc.add_(g.float())
            del gt
            kf.cur = "sampled"
            torch.autograd.grad(F.cross_entropy(lg, sample_labels(lg, gen), reduction="sum"), params[: 2 * npair])
            del lg
            nh_pos[h] += npos[ci]; nh_tgt[h] += ntgt[ci]
            torch.cuda.synchronize(); tp.append(time.time() - ta)
            if ci == 0:
                print(json.dumps({"event": "first_ctx", "sec": tp[0],
                                  "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
            if ci + 1 in cos_counts:
                rows = []
                for i in range(npair):
                    gA = G[0][2 * i] + G[1][2 * i]
                    gB = G[0][2 * i + 1] + G[1][2 * i + 1]
                    DA, DB = D[2 * i], D[2 * i + 1]
                    rows.append({"cos_A": cosv(gA, DA), "cos_B": cosv(gB, DB),
                                 "cos_AB": (((gA * DA).sum() + (gB * DB).sum())
                                            / torch.sqrt((gA.square().sum() + gB.square().sum())
                                                         * (DA.square().sum() + DB.square().sum()))).item()})
                cos_rows[ci + 1] = rows
        kf.detach()
        for p in params:
            p.requires_grad_(False)
        print(json.dumps({"event": "passes", "ckpt": lb, "sec_per_ctx": float(np.mean(tp)),
                          "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)

        # ---- per-matrix oracles (float64)
        rows, tm = [], []
        keep_all = {}
        Ntgt, Npos = sum(nh_tgt), sum(nh_pos)
        for i in range(npair):
            torch.cuda.synchronize(); ta = time.time()
            A, B, _ = trip[i]
            A, B = A.detach().double(), B.detach().double()
            DA, DB = D[2 * i].double(), D[2 * i + 1].double()
            s = kf.scale(i)
            gh = [(G[h][2 * i].double() / nh_tgt[h], G[h][2 * i + 1].double() / nh_tgt[h]) for h in (0, 1)]
            Sxh = [kf.Sx[h][i].double() for h in (0, 1)]
            Hh = [kf.H[h][i].double() for h in (0, 1)]
            data = {"all": dict(gA=(G[0][2 * i] + G[1][2 * i]).double() / Ntgt,
                                gB=(G[0][2 * i + 1] + G[1][2 * i + 1]).double() / Ntgt,
                                Sx=(Sxh[0] + Sxh[1]) / Npos, H=(Hh[0] + Hh[1]) / Ntgt)}
            for h in (0, 1):
                data[f"h{h}"] = dict(gA=gh[h][0], gB=gh[h][1], Sx=Sxh[h] / nh_pos[h], H=Hh[h] / nh_tgt[h])
            del Sxh, Hh
            Ea = Eb = None
            if a.k > 0:
                Ea = torch.linalg.eigh(sym(data["all"]["Sx"]).float())[1][:, -a.k:].double()
                Eb = torch.linalg.eigh(sym(data["all"]["H"]).float())[1][:, -a.k:].double()
            keep = {} if a.big_dir else None
            o = pair_oracle(A, B, DA, DB, s, data, a.k, Ea, Eb, keep=keep)
            if keep is not None:
                keep_all.update({f"{i}/{k_}": v for k_, v in keep.items()})
            o["cos_halves_A"] = cosv(gh[0][0], gh[1][0])
            o["cos_halves_B"] = cosv(gh[0][1], gh[1][1])
            o.update(name=names[i], type=types[i], prec_A=prec[2 * i], prec_B=prec[2 * i + 1],
                     cos={str(n): cos_rows[n][i] for n in cos_counts})
            rows.append(o)
            del data
            torch.cuda.synchronize(); tm.append(time.time() - ta)
            if i == 0 or i == 4:
                print(json.dumps({"event": "matrix", "i": i, "type": types[i], "sec": tm[-1],
                                  "in": o["in"], "ho01": o["ho01"]}), flush=True)
        del kf, G, D
        torch.cuda.empty_cache()
        step = int(meta["step"])
        if a.big_dir:
            os.makedirs(a.big_dir, exist_ok=True)
            np.savez_compressed(os.path.join(a.big_dir, f"{lb}_step{step}.npz"), names=np.array(names[:npair]),
                                **keep_all)
        result["ckpts"][lb] = {"path": path, "step": step, "optimizer": eff, "command": cmd,
                               "n_pos_halves": nh_pos, "n_tgt_halves": nh_tgt, "sec_step": t_step,
                               "sec_per_ctx": float(np.mean(tp)), "sec_per_matrix": float(np.mean(tm)),
                               "sec_total": time.time() - tc, "check": chk, "rows": rows}
        print(json.dumps({"event": "ckpt_done", "ckpt": lb, "sec": time.time() - tc}), flush=True)
        json.dump(result, open(os.path.join(a.out_dir, "per_matrix.json"), "w"))
    result["sec_total"] = time.time() - t0
    json.dump(result, open(os.path.join(a.out_dir, "per_matrix.json"), "w"))
    print(json.dumps({"event": "done", "sec": result["sec_total"]}), flush=True)


if __name__ == "__main__":
    main()
