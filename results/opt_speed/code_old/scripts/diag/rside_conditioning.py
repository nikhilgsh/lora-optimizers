"""Rank-side (r x r) curvature conditioning of LoRA factors at checkpoints: actual gauge vs balanced gauge.

Per adapted module (scaling s, A: r x d_in, B: d_out x r, BA = U Σ Vᵀ):
    H  = Σ_t δ_t δ_tᵀ  (δ_t = dLoss/d module output at position t),   Sx = Σ_t x_t x_tᵀ (module input)
    C_A = s² Bᵀ H B,  C_B = s² A Sx Aᵀ                                        (actual gauge)
    C~_A = Σ^½ R_A Σ^½,  R_A = Uᵀ H U;   C~_B = Σ^½ R_B Σ^½,  R_B = Vᵀ Sx V      (balanced gauge B~ = UΣ^½, A~ = Σ^½Vᵀ)
(s² and the position normalisation are common factors; every reported statistic is scale-free.)

Only r x r objects are ever formed. With B = Q_B R_B (QR) and Aᵀ = Q_A L_Aᵀ (QR of Aᵀ, so A = L_A Q_Aᵀ), each
position's x and δ are projected onto Q_A / Q_B inside the KFACFactors hooks (ProjectedKFAC), giving
Sp = Q_Aᵀ Sx Q_A and Hp = Q_Bᵀ H Q_B exactly. The core K = R_B L_A = W Σ Zᵀ (r x r SVD) gives U = Q_B W, V = Q_A Z, so
    C_A = R_Bᵀ Hp R_B,   R_A = Wᵀ Hp W,   C_B = L_A Sp L_Aᵀ,   R_B = Zᵀ Sp Z.
H is accumulated twice per pass: true labels (empirical Fisher) and labels sampled from the model (Fisher / GN).

Step effect: for momentum M_A (r x d_in), M_B (d_out x r) from the optimizer state, cos(polar(T0 M_A), polar(Tp M_A))
from r x r Grams only (polar(X) = (XXᵀ)^-½ X, so <polar X0, polar Xp> = tr((X0X0ᵀ)^-½ X0Xpᵀ (XpXpᵀ)^-½)):
    actual    T0 = I,  Tp = C_A^-p
    balanced  T0 = Gt, Tp = C~_A^-p Gt,  Gt = Σ^-½ Zᵀ L_Aᵀ (factor gradients transform as M~_A = G^-ᵀ M_A for A~ = GA)
    literal   T0 = I,  Tp = C~_A^-p     (the balanced-gauge conditioner applied to the actual-gauge momentum)
and mirrored for B (M~_B = M_B Rᵀ_B W Σ^-½). C^-p uses relative damping (C + δ λ_max I), δ = --damp.

Usage: python scripts/diag/rside_conditioning.py --ckpt label=/path/ckpt_stepN [--ckpt ...] --out_dir results/x
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from scipy.stats import spearmanr

from lora_playground.branch_curv_est import KFACFactors, sample_labels
from lora_playground.checkpoint import _load_adapter_state, read_checkpoint
from lora_playground.data import PackingCollator, PadToMaxCollator, pack_documents
from lora_playground.training_kernel import build_peft_model, count_tokens
from lora_playground.utils import collect_lora_pairs_named

TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LABELS = ("true", "sampled")
PS = (0.25, 0.5)


class ProjectedKFAC(KFACFactors):
    """KFACFactors whose hooks project each valid position's input onto Q_in[i] (d_in x r) and output gradient onto
    Q_out[i] (d_out x r) before the Gram, so Sxx[i] = Q_inᵀ (Σ x xᵀ) Q_in and H[label][i] = Q_outᵀ (Σ δ δᵀ) Q_out are
    r x r (float64 accumulators). `valid` (bool over flattened positions) drops the packed pad tail; `cur` selects the
    label variant the next backward feeds."""

    def __init__(self, bare_model, names, Q_in, Q_out):
        super().__init__(bare_model, names)
        n = len(names)
        self.Q_in, self.Q_out = Q_in, Q_out
        self.H = {lb: [None] * n for lb in LABELS}
        self.nH = {lb: [0] * n for lb in LABELS}
        self.cur, self.valid = None, None

    @staticmethod
    def _gram(acc, cnt, i, v, Q, valid):
        v = v.detach().reshape(-1, v.shape[-1])[valid].float() @ Q
        g = (v.T @ v).double()
        acc[i] = g if acc[i] is None else acc[i].add_(g)
        cnt[i] += v.shape[0]

    def attach(self):
        for i, m in enumerate(self.mods):
            def fwd(mod, inp, out, i=i):
                self._gram(self.Sxx, self.nx, i, inp[0], self.Q_in[i], self.valid)
                if out.requires_grad:
                    out.register_hook(lambda g, i=i: self._gram(self.H[self.cur], self.nH[self.cur], i, g,
                                                                self.Q_out[i], self.valid))
            self.handles.append(m.register_forward_hook(fwd))


def eigsym(X):
    return torch.linalg.eigvalsh(0.5 * (X + X.T))


def spread_kappa(ev, floor_rel=1e-300):
    ev = ev.clamp_min(ev.max() * floor_rel if floor_rel > 0 else 0).clamp_min(1e-300)
    le = ev.log()
    return le.std(unbiased=False).item(), (ev.max() / ev.min()).item(), int((ev <= ev.max() * 1e-12).sum())


def mpow(C, p, damp):
    """(C + damp λ_max I)^-p for symmetric PSD C (float64)."""
    ev, Ev = torch.linalg.eigh(0.5 * (C + C.T))
    ev = ev.clamp_min(0) + damp * ev.max().clamp_min(1e-300)
    return (Ev * ev.pow(-p)) @ Ev.T


def inv_sqrt_pinv(G, rel=1e-12):
    ev, Ev = torch.linalg.eigh(0.5 * (G + G.T))
    keep = ev > ev.max() * rel
    inv = torch.where(keep, ev.clamp_min(1e-300).rsqrt(), torch.zeros_like(ev))
    return (Ev * inv) @ Ev.T, int(keep.sum())


def polar_cos(S, T0, Tp):
    """cos(polar(T0 M), polar(Tp M)) given S = M Mᵀ (A side; for B pass S = MᵀM and the right-side transforms
    transposed, the formula is identical)."""
    K0, r0 = inv_sqrt_pinv(T0 @ S @ T0.T)
    Kp, rp = inv_sqrt_pinv(Tp @ S @ Tp.T)
    return (torch.trace(K0 @ (T0 @ S @ Tp.T) @ Kp) / (r0 * rp) ** 0.5).item()


def r2_slope(x, y):
    x, y = x - x.mean(), y - y.mean()
    c = (x * y).sum()
    return (c * c / ((x * x).sum() * (y * y).sum())).item(), (c / (x * x).sum()).item()


def pair_stats(A, B, Sp, Hp, MA, MB, s, damp):
    """All per-pair statistics (float64, r x r). Sp/Hp: projected input / output Grams (dict label -> Hp)."""
    A, B = A.double(), B.double()
    QA, LAt = torch.linalg.qr(A.T)            # Aᵀ = Q_A L_Aᵀ
    LA = LAt.T
    QB, RB = torch.linalg.qr(B)
    W, sig, Zt = torch.linalg.svd(RB @ LA)
    Z = Zt.T
    sig = sig * s
    out = {}
    AA, BB = A @ A.T, B.T @ B
    nA, nB = AA.trace().item(), BB.trace().item()
    out["imb"] = (nA - nB) / (nA + nB)
    out["imb_gram"] = (torch.linalg.norm(AA - BB) / (torch.linalg.norm(AA) + torch.linalg.norm(BB))).item()
    out["sig_max"], out["sig_min"] = sig.max().item(), sig.min().item()
    ls = sig.clamp_min(1e-300).log()
    out["spread_Sigma"] = ls.std(unbiased=False).item()
    out["kappa_Sigma"] = (sig.max() / sig.min().clamp_min(1e-300)).item()
    sh = sig.sqrt()
    sides = {}
    for lb, H in Hp.items():
        sides[f"A_{lb}"] = dict(C=s * s * RB.T @ H @ RB, R=W.T @ H @ W)
    sides["B"] = dict(C=s * s * LA @ Sp @ LA.T, R=Z.T @ Sp @ Z)
    # momentum Grams and balanced-gauge transforms
    SA = MA.double() @ MA.double().T if MA is not None else None
    SB = MB.double().T @ MB.double() if MB is not None else None
    GtA = (1 / sh)[:, None] * (Z.T @ LA.T)          # M~_A = GtA M_A
    GtB = (1 / sh)[:, None] * (W.T @ RB)            # M~_B = M_B GtBᵀ
    for key, d in sides.items():
        C, R = d["C"], d["R"]
        Ct = sh[:, None] * R * sh[None, :]
        evC, evCt, evR = eigsym(C), eigsym(Ct), eigsym(R)
        o = {}
        for nm, ev in (("C", evC), ("Ct", evCt), ("R", evR)):
            sp, ka, nz = spread_kappa(ev)
            o[f"spread_{nm}"], o[f"kappa_{nm}"], o[f"nzero_{nm}"] = sp, ka, nz
        lct = evCt.clamp_min(evCt.max() * 1e-300).clamp_min(1e-300).log().sort().values
        o["R2_Ct_on_Sigma"], o["slope_Ct_on_Sigma"] = r2_slope(ls.sort().values, lct)
        # sorted-vs-sorted R² is near 1 for ANY two monotone sequences; two unsorted reads of how much of C~'s spread
        # is Σ's: the variance share spread(Σ)²/spread(C~)², and the index-paired decomposition of the U-basis diagonal
        # ln C~_ii = ln σ_i + ln R_ii (R² of ln C~_ii on ln σ_i, and var(ln σ)/var(ln C~_ii))
        o["varshare_Sigma"] = out["spread_Sigma"] ** 2 / max(o["spread_Ct"] ** 2, 1e-300)
        ldiag = Ct.diagonal().clamp_min(1e-300).log()
        o["R2_diagCt_on_Sigma"], _ = r2_slope(ls, ldiag)
        o["varshare_Sigma_diag"] = (ls.var(unbiased=False) / ldiag.var(unbiased=False)).item()
        o["offdiag_frac_R"] = ((R.pow(2).sum() - R.diagonal().pow(2).sum()) / R.pow(2).sum()).item()
        o["gap"] = o["spread_C"] - o["spread_Ct"]
        S, Gt = (SA, GtA) if key.startswith("A") else (SB, GtB)
        if S is not None:
            I = torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
            for p in PS:
                Cp, Ctp = mpow(C, p, damp), mpow(Ct, p, damp)
                o[f"cos_actual_p{p}"] = polar_cos(S, I, Cp)
                o[f"cos_balanced_p{p}"] = polar_cos(S, Gt, Ctp @ Gt)
                o[f"cos_literal_p{p}"] = polar_cos(S, I, Ctp)
        out[key] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--ckpt", action="append", default=[], help="label=/path/to/ckpt_stepN (repeatable)")
    ap.add_argument("--n_ctx", type=int, default=16)
    ap.add_argument("--ctx_doc_start", type=int, default=0, help="first eval-split document packed into contexts")
    ap.add_argument("--eval_batches", type=int, default=0, help="0 = full eval split (the logged eval)")
    ap.add_argument("--damp", type=float, default=1e-4, help="relative damping of C^-p in the step comparison")
    ap.add_argument("--max_pairs", type=int, default=0, help="debug: only the first N pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.summarize_only:
        return summarize(a.out_dir)
    t0 = time.time()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    ckpts = [c.split("=", 1) for c in a.ckpt]
    cmds = {lb: json.load(open(os.path.join(p, "meta.json")))["cfg_snapshot"]["command"] for lb, p in ckpts}
    get = lambda cmd, k: cmd.split(f"--{k} ")[1].split()[0]
    cmd0 = cmds[ckpts[0][0]]
    for lb, cmd in cmds.items():
        for k in ("model_name", "lora_r", "lora_alpha", "data_dir", "max_seq_length"):
            assert get(cmd, k) == get(cmd0, k), (lb, k)
    r, alpha, S = int(get(cmd0, "lora_r")), int(get(cmd0, "lora_alpha")), int(get(cmd0, "max_seq_length"))
    peft = build_peft_model(model_name=get(cmd0, "model_name"), training_mode="lora", target_modules="all-linear",
                            lora_r=r, lora_alpha=alpha, lora_dropout=0.0, dtype=torch.bfloat16,
                            attn_implementation="sdpa", use_liger=False, liger_flce=False,
                            gradient_checkpointing=False, compile_mode=None, device=dev, world_size=1, local_rank=0)
    bare = peft.bare_model
    bare.eval()
    for p in bare.parameters():
        p.requires_grad_(False)
    trip = collect_lora_pairs_named(bare, "default")
    names = [nm for _, _, nm in trip]
    npair = len(trip) if a.max_pairs <= 0 else a.max_pairs
    types = [next(t for t in TYPES if f".{t}[" in nm) for nm in names]
    print(json.dumps({"event": "model", "pairs": len(trip), "sec": time.time() - t0}), flush=True)

    # held-out data: the eval split (per-document rows); contexts = its documents packed into S-token slots
    ev = load_from_disk(os.path.join(get(cmd0, "data_dir"), "eval"))
    tok_pad = bare.config.pad_token_id if bare.config.pad_token_id is not None else 128001
    docs, j = [], a.ctx_doc_start
    slots = []
    while len(slots) < a.n_ctx + 1 and j < len(ev):
        docs.append({"input_ids": list(ev[j]["input_ids"])[:S], "prompt_len": int(ev[j]["prompt_len"])})
        j += 1
        if len(docs) % 8 == 0:
            slots = pack_documents(docs, S, tok_pad)
    slots = pack_documents(docs, S, tok_pad)[: a.n_ctx]        # drop the last (possibly partial) slot
    pc = PackingCollator(seq_length=S, mask_dtype=torch.float32)
    ctx = [{k: v.to(dev) for k, v in pc([sl]).items()} for sl in slots]
    valid = [torch.arange(S, device=dev) < sum(sl["doc_lens"]) for sl in slots]
    n_pos = int(sum(v.sum().item() for v in valid))
    n_tgt = int(sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx))
    print(json.dumps({"event": "contexts", "n_ctx": len(ctx), "docs": len(docs), "positions": n_pos,
                      "target_tokens": n_tgt}), flush=True)

    # eval loader mirroring train.evaluate (PadToMaxCollator, batch_size of the run, loss x count_tokens)
    epc = PadToMaxCollator(seq_length=S, pad_token_id=tok_pad)

    def eval_loss(bs):
        tot, nt = 0.0, 0
        with torch.no_grad():
            for b0 in range(0, len(ev), bs):
                if a.eval_batches and b0 // bs >= a.eval_batches:
                    break
                batch = {k: v.to(dev) for k, v in epc([ev[i] for i in range(b0, min(b0 + bs, len(ev)))]).items()}
                k = count_tokens(batch)
                tot += float(bare(**batch).loss) * k
                nt += k
        return tot / nt

    result = {"args": vars(a), "names": names[:npair], "types": types[:npair], "n_ctx": len(ctx), "positions": n_pos,
              "target_tokens": n_tgt, "ctx_docs": [a.ctx_doc_start, j], "ckpts": {}}
    for lb, path in ckpts:
        tc = time.time()
        ck = read_checkpoint(path, adapter_in_memory=True)
        cmd = cmds[lb]
        for nm_, p_ in bare.named_parameters():     # base weights back to the run's bf16; adapters untouched
            if "lora_" not in nm_:
                p_.data = p_.data.to(torch.bfloat16)
        _load_adapter_state(bare, ck["adapter"])
        for p in bare.parameters():
            p.requires_grad_(False)
        trip = collect_lora_pairs_named(bare, "default")      # loading may replace the Parameter objects
        assert [nm for _, _, nm in trip] == names
        params = [p for A, B, _ in trip for p in (A, B)]
        A0, B0, _ = trip[0]
        key0 = [k for k in ck["adapter"] if "layers.0.self_attn.q_proj.lora_A" in k][0]
        assert torch.equal(A0.detach().cpu().to(ck["adapter"][key0].dtype), ck["adapter"][key0]), "adapter not loaded"
        te = time.time()
        el = eval_loss(int(get(cmd, "batch_size")))
        t_eval = time.time() - te
        print(json.dumps({"event": "eval", "ckpt": lb, "eval_loss": el, "adapter_dtype": str(A0.dtype),
                          "sec": t_eval}), flush=True)

        # momentum
        pay = ck["payload"]
        MA, MB = [None] * npair, [None] * npair
        if pay.get("pair_state"):
            ps = pay["pair_state"]
            for i in range(npair):
                MA[i], MB[i] = ps[i]["m_A"], ps[i]["m_B"]
            mom_src = "pair_state m_A/m_B"
        else:
            st = pay["pytorch_state"]["state"]
            for i in range(npair):
                MA[i], MB[i] = st[2 * i]["momentum"], st[2 * i + 1]["momentum"]
            mom_src = "pytorch_state momentum (params ordered A0,B0,A1,...)"
        for i in range(npair):
            A, B, _ = trip[i]
            assert MA[i].shape == A.shape and MB[i].shape == B.shape, (i, MA[i].shape, A.shape, MB[i].shape, B.shape)

        # curvature passes in float32
        bare.float()
        for p in params:
            p.requires_grad_(True)
        QA, QB = [], []
        for i in range(len(trip)):
            A, B, _ = trip[i]
            QA.append(torch.linalg.qr(A.detach().double().T)[0].float())
            QB.append(torch.linalg.qr(B.detach().double())[0].float())
        kf = ProjectedKFAC(bare, names, QA, QB)
        gen = torch.Generator(device=dev).manual_seed(a.seed)
        kf.attach()
        tp = []
        for c, vmask in zip(ctx, valid):
            torch.cuda.synchronize(); ta = time.time()
            kf.valid = vmask
            kw = {k: v for k, v in c.items() if k != "labels"}
            lg = bare(**kw).logits[:, :-1].float()
            m = c["labels"][:, 1:] != -100
            lg = lg[m]
            y = c["labels"][:, 1:][m]
            kf.cur = "true"
            torch.autograd.grad(F.cross_entropy(lg, y, reduction="sum"), params, retain_graph=True)
            kf.cur = "sampled"
            torch.autograd.grad(F.cross_entropy(lg, sample_labels(lg, gen), reduction="sum"), params)
            del lg
            torch.cuda.synchronize(); tp.append(time.time() - ta)
        kf.detach()
        for p in params:
            p.requires_grad_(False)
        assert len(set(kf.nx)) == 1 and kf.nx[0] == n_pos, kf.nx[:3]
        print(json.dumps({"event": "passes", "ckpt": lb, "sec_per_ctx": float(np.mean(tp)),
                          "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
        rows = []
        tm = []
        for i in range(npair):
            A, B, _ = trip[i]
            torch.cuda.synchronize(); ta = time.time()
            row = pair_stats(A.detach(), B.detach(), kf.Sxx[i], {lb_: kf.H[lb_][i] for lb_ in LABELS},
                             MA[i].to(dev), MB[i].to(dev), kf.scale(i), a.damp)
            torch.cuda.synchronize(); tm.append(time.time() - ta)
            if i == 0:
                print(json.dumps({"event": "one_matrix", "sec": tm[0]}), flush=True)
            row.update(name=names[i], type=types[i])
            rows.append(row)
        del kf
        torch.cuda.empty_cache()
        step = int(ck["meta"]["step"])
        result["ckpts"][lb] = {"path": path, "step": step, "optimizer": get(cmd, "optimizer"),
                               "command": cmd, "eval_loss_recomputed": el, "momentum_source": mom_src,
                               "sec_eval": t_eval, "sec_per_ctx": float(np.mean(tp)),
                               "sec_per_matrix": float(np.mean(tm)), "sec_total": time.time() - tc, "rows": rows}
        print(json.dumps({"event": "ckpt_done", "ckpt": lb, "sec": time.time() - tc}), flush=True)
        json.dump(result, open(os.path.join(a.out_dir, "per_matrix.json"), "w"))
    result["sec_total"] = time.time() - t0
    json.dump(result, open(os.path.join(a.out_dir, "per_matrix.json"), "w"))
    summarize(a.out_dir)
    print(json.dumps({"event": "done", "sec": result["sec_total"]}), flush=True)


METRICS = ("spread_C", "spread_Ct", "spread_Sigma", "spread_R", "kappa_C", "kappa_Ct", "kappa_Sigma", "kappa_R",
           "R2_Ct_on_Sigma", "slope_Ct_on_Sigma", "varshare_Sigma", "R2_diagCt_on_Sigma", "varshare_Sigma_diag",
           "offdiag_frac_R", "gap") + tuple(
    f"cos_{g}_p{p}" for g in ("actual", "balanced", "literal") for p in PS)


def _q(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "q25": float(np.quantile(x, 0.25)), "q75": float(np.quantile(x, 0.75)),
            "n": int(x.size)}


def summarize(out_dir):
    res = json.load(open(os.path.join(out_dir, "per_matrix.json")))
    summ = {"n_ctx": res["n_ctx"], "positions": res["positions"], "target_tokens": res["target_tokens"],
            "ckpts": {}}
    lines = []
    for lb, ck in res["ckpts"].items():
        rows = ck["rows"]
        types = [rw["type"] for rw in rows]
        cs = {k: ck[k] for k in ("path", "step", "optimizer", "eval_loss_recomputed", "momentum_source", "sec_eval",
                                  "sec_per_ctx", "sec_per_matrix", "sec_total")}
        cs["imb"] = {g: _q([rw["imb"] for rw, t in zip(rows, types) if g == "all" or t == g]) for g in ("all",) + TYPES}
        cs["abs_imb"] = _q([abs(rw["imb"]) for rw in rows])
        cs["imb_gram"] = _q([rw["imb_gram"] for rw in rows])
        cs["sides"] = {}
        for side in ("A_true", "A_sampled", "B"):
            sd = {}
            for g in ("all",) + TYPES:
                sel = [rw for rw, t in zip(rows, types) if g == "all" or t == g]
                sel_sig = [dict(rw[side], spread_Sigma=rw["spread_Sigma"], kappa_Sigma=rw["kappa_Sigma"]) for rw in sel]
                sd[g] = {m: _q([x[m] for x in sel_sig]) for m in METRICS if m in sel_sig[0]}
            gap = np.array([rw[side]["gap"] for rw in rows])
            aimb = np.array([abs(rw["imb"]) for rw in rows])
            rho, pv = spearmanr(aimb, gap)
            order = np.argsort(aimb)
            sd["H1"] = {"spearman_gap_vs_absimb": float(rho), "p": float(pv),
                        "gap_median_10_most_balanced": float(np.median(gap[order[:10]])),
                        "gap_median_10_least_balanced": float(np.median(gap[order[-10:]]))}
            ratio = np.array([rw[side]["spread_R"] / rw[side]["spread_Ct"] for rw in rows])
            sd["H2"] = {"median_ratio_spreadR_over_spreadCt": float(np.median(ratio)),
                        "ratio_of_medians": sd["all"]["spread_R"]["median"] / sd["all"]["spread_Ct"]["median"],
                        "P1_spreadR_lt_half_spreadCt": bool(sd["all"]["spread_R"]["median"]
                                                            < 0.5 * sd["all"]["spread_Ct"]["median"]),
                        "P2_R2_gt_0.7": bool(sd["all"]["R2_Ct_on_Sigma"]["median"] > 0.7)}
            cs["sides"][side] = sd
        summ["ckpts"][lb] = cs
        # text
        lines.append(f"=== {lb}: {ck['optimizer']} step {ck['step']}  ({ck['path']})")
        lines.append(f"eval_loss recomputed {ck['eval_loss_recomputed']:.6f}; momentum: {ck['momentum_source']}")
        lines.append(f"imb median {cs['imb']['all']['median']:+.4f} [IQR {cs['imb']['all']['q25']:+.4f}, "
                     f"{cs['imb']['all']['q75']:+.4f}], |imb| median {cs['abs_imb']['median']:.4f}, "
                     f"imb_gram median {cs['imb_gram']['median']:.4f}")
        lines.append("imb median by type: " + ", ".join(f"{t.split('_')[0]} {cs['imb'][t]['median']:+.3f}"
                                                      for t in TYPES))
        for side, sd in cs["sides"].items():
            lines.append(f"--- side {side}  (median [q25, q75] over {sd['all']['spread_C']['n']} matrices)")
            for m in METRICS:
                if m not in sd["all"]:
                    continue
                q = sd["all"][m]
                fmt = "{:.3g}" if m.startswith("kappa") else "{:.3f}"
                bytype = " | ".join(f"{t.split('_')[0]} " + fmt.format(sd[t][m]["median"]) for t in TYPES)
                lines.append(f"  {m:22s} " + fmt.format(q["median"]) + " [" + fmt.format(q["q25"]) + ", "
                             + fmt.format(q["q75"]) + "]   by type: " + bytype)
            lines.append(f"  H1: Spearman(gap, |imb|) = {sd['H1']['spearman_gap_vs_absimb']:+.3f} "
                         f"(p = {sd['H1']['p']:.2g}); gap median 10 most / least balanced = "
                         f"{sd['H1']['gap_median_10_most_balanced']:.3f} / {sd['H1']['gap_median_10_least_balanced']:.3f}")
            lines.append(f"  H2: median spread(R)/spread(C~) per matrix = {sd['H2']['median_ratio_spreadR_over_spreadCt']:.3f}; "
                         f"P1 {sd['H2']['P1_spreadR_lt_half_spreadCt']}, P2 {sd['H2']['P2_R2_gt_0.7']}")
        lines.append(f"timing: eval {ck['sec_eval']:.0f} s, {ck['sec_per_ctx']:.2f} s per context (true + sampled "
                     f"backward), {ck['sec_per_matrix'] * 1e3:.0f} ms per matrix stats, {ck['sec_total']:.0f} s total")
        lines.append("")
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    head = (f"contexts: {res['n_ctx']} x 2048-token packed slots of eval-split documents {res['ctx_docs']}, "
            f"{res['positions']} positions, {res['target_tokens']} target tokens\n\n")
    open(os.path.join(out_dir, "summary.txt"), "w").write(head + "\n".join(lines))
    print(head + "\n".join(lines))


if __name__ == "__main__":
    main()
