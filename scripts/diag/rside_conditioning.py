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
from lora_playground.third_party.dimuon import _conditioner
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


def psd_sqrt(S):
    ev, Ev = torch.linalg.eigh(0.5 * (S + S.T))
    return (Ev * ev.clamp_min(0).sqrt()) @ Ev.T, ev


def polar_sq(X):
    u, _, vh = torch.linalg.svd(X)
    return u @ vh


def eig_overlap(P, C, k):
    """Mean over P's top-k eigenvectors of max_j |<p_i, c_j>| over all eigenvectors c_j of C."""
    _, EP = torch.linalg.eigh(0.5 * (P + P.T))
    _, EC = torch.linalg.eigh(0.5 * (C + C.T))
    return (EP[:, -k:].T @ EC).abs().amax(1).mean().item()


def commute_stats(P, X, cos_measured, side):
    """Identity check: M = Q P with P = (MMᵀ)^½ on the left (A) or (MᵀM)^½ on the right (B), so
    cos(polar(XM), polar(M)) = tr(polar(XP))/r (A; tr(polar(PX))/r for B). comm = ||XP - PX||_F / ||XP||_F."""
    r = P.shape[0]
    XP = X @ P if side == "A" else P @ X
    cos_id = (torch.trace(polar_sq(XP)) / r).item()
    c = (torch.linalg.norm(X @ P - P @ X) / torch.linalg.norm(XP)).item()
    return {"cos_identity": cos_id, "comm": c, "cos_identity_absdiff": abs(cos_id - cos_measured)}


def polar_rows(M):
    """polar of a wide (r x d) matrix via its r x r Gram: (M Mᵀ)^-½ M (float64)."""
    K, _ = inv_sqrt_pinv(M @ M.T)
    return K @ M


def rearrangement_rotation(X, Y, L):
    """O2 minimising tr(Oᵀ X O Y): maps Y's eigvecs (ascending) onto X's eigvecs (descending), O = U_X,dec V_Y,incᵀ,
    each eigvec pair's sign chosen to make <L, O> as large as possible (signs leave the quadratic term unchanged)."""
    _, U = torch.linalg.eigh(0.5 * (X + X.T))
    _, V = torch.linalg.eigh(0.5 * (Y + Y.T))
    Ud = U.flip(1)
    sgn = torch.sign(((Ud.T @ L) * V.T).sum(1))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    return (Ud * sgn) @ V.T


def second_order(L, X, Y, O_kfac, n_pos):
    """Step -t O Q (A: dA = -t O Q; B: dB = -t Q O). K-FAC model of the decrease
        dec(t, O) = t <L, O> - t²/2 q(O),   q(O) = tr(Oᵀ X O Y) / n_pos,
    A: L = G_A Qᵀ, X = C_A = Bᵀ H B, Y = Sx_Q = Q Sx Qᵀ;  B: L = Q_Bᵀ G_B, X = Q_Bᵀ H Q_B, Y = C_B = A Sx Aᵀ
    (sum-CE gradient, H from sampled labels, Sx over the same n_pos positions). max_t dec = <L,O>²/(2 q(O)) if <L,O> > 0."""
    r = L.shape[0]
    I = torch.eye(r, dtype=L.dtype, device=L.device)
    O1 = polar_sq(L)
    O2 = rearrangement_rotation(X, Y, L)
    o = {"lin_I": torch.trace(L).item(), "cos_O1": (torch.trace(O1) / r).item(),
         "comm_XY": (torch.linalg.norm(X @ Y - Y @ X) / torch.linalg.norm(X @ Y)).item()}
    o["lin_ratio_O1"] = (L * O1).sum().item() / o["lin_I"]
    dec = {}
    for nm, O in (("I", I), ("O1", O1), ("Okfac", O_kfac), ("O2", O2)):
        g = (L * O).sum().item()
        q = torch.trace(O.T @ X @ O @ Y).item() / n_pos
        dec[nm] = g * g / (2 * q) if g > 0 else 0.0
        o[f"lin_{nm}"], o[f"quad_{nm}"] = g, q
    for nm in ("O1", "Okfac", "O2"):
        o[f"dec_ratio_{nm}"] = dec[nm] / dec["I"] if dec["I"] > 0 else float("nan")
        o[f"cos_{nm}"] = (torch.trace({"O1": O1, "Okfac": O_kfac, "O2": O2}[nm]) / r).item()
    o["dec_I"] = dec["I"]
    return o


def pair_stats(A, B, Sp, Hp, MA, MB, s, damp, keep=None, dimuon_damp=1e-4, so=None):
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
            Pm, evP = psd_sqrt(S)
            I = torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
            for p in PS:
                Cp, Ctp = mpow(C, p, damp), mpow(Ct, p, damp)
                o[f"cos_actual_p{p}"] = polar_cos(S, I, Cp)
                o[f"cos_balanced_p{p}"] = polar_cos(S, Gt, Ctp @ Gt)
                o[f"cos_literal_p{p}"] = polar_cos(S, I, Ctp)
                cs_ = commute_stats(Pm, Cp, o[f"cos_actual_p{p}"], key[0])
                o[f"cosid_absdiff_p{p}"] = cs_["cos_identity_absdiff"]
                o[f"comm_p{p}"] = cs_["comm"]
            for k_ in (8, 32):
                o[f"eigoverlap_P_C_k{k_}"] = eig_overlap(Pm, C, k_)
            o["rank_P"] = int((evP > evP.max() * 1e-12).sum())
            # DiMuon's own r-side diagonal conditioner from the same stored momentum: A left (row energies), B right
            Mraw = MA if key.startswith("A") else MB
            xd = _conditioner(Mraw.double(), -1 if key.startswith("A") else -2, dimuon_damp)
            Xd = torch.diag(xd)
            o["cos_dimuon_rcond"] = polar_cos(S, I, Xd)
            cs_ = commute_stats(Pm, Xd, o["cos_dimuon_rcond"], key[0])
            o["comm_dimuon_rcond"] = cs_["comm"]
            o["cosid_absdiff_dimuon"] = cs_["cos_identity_absdiff"]
            if keep is not None:
                keep[f"{key}_C"] = C.float().cpu().numpy()
                keep[f"{key}_Ct"] = Ct.float().cpu().numpy()
                keep[f"{key[0]}_P"] = Pm.float().cpu().numpy()
        out[key] = o
    if so is not None:
        # so: dict with L_A, SxQ (r x r, Q = polar(M_A)), L_B, HQ (Q_Bᵀ H_sampled Q_B), n_pos
        CA_s = s * s * RB.T @ Hp["sampled"] @ RB
        CB = s * s * LA @ Sp @ LA.T
        PA, _ = psd_sqrt(SA)
        PB, _ = psd_sqrt(SB)
        OkA = polar_sq(mpow(CA_s, 0.5, damp) @ PA)
        OkB = polar_sq(PB @ mpow(CB, 0.5, damp))
        out["so_A"] = second_order(so["L_A"], CA_s, so["SxQ"], OkA, so["n_pos"])
        out["so_B"] = second_order(so["L_B"], so["HQ"], CB, OkB, so["n_pos"])
        if keep is not None:
            for k in ("L_A", "SxQ", "L_B", "HQ"):
                keep[k] = so[k].float().cpu().numpy()
    if keep is not None:
        keep["sigma"] = sig.float().cpu().numpy()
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
    ap.add_argument("--save_rr_dir", default=None, help="save per-matrix r x r C, C~, P, sigma (float32 npz) here")
    ap.add_argument("--append_summary_to", default=None, help="append the commutation section to this summary.txt")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.summarize_only:
        summarize(a.out_dir)
        return summarize_commute(a.out_dir, a.append_summary_to) if a.append_summary_to else None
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
        QA, QB, QpA, QpB = [], [], [], []
        for i in range(len(trip)):
            A, B, _ = trip[i]
            QA.append(torch.linalg.qr(A.detach().double().T)[0].float())
            QB.append(torch.linalg.qr(B.detach().double())[0].float())
        for i in range(npair):     # Q = polar(M): hook bases are [Q_A | Qᵀ] (d_in x 2r) and [Q_B | Q_B_polar] (d_out x 2r)
            QpA.append(polar_rows(MA[i].to(dev).double()).float())
            QpB.append(polar_rows(MB[i].to(dev).double().T).T.float())
            QA[i] = torch.cat([QA[i], QpA[i].T], 1)
            QB[i] = torch.cat([QB[i], QpB[i]], 1)
        gsum = None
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
            gt = torch.autograd.grad(F.cross_entropy(lg, y, reduction="sum"), params, retain_graph=True)
            gsum = [g.float() for g in gt] if gsum is None else [a_.add_(g.float()) for a_, g in zip(gsum, gt)]
            del gt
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
        rr = {}
        for i in range(npair):
            A, B, _ = trip[i]
            torch.cuda.synchronize(); ta = time.time()
            Sx2, H2 = kf.Sxx[i], {lb_: kf.H[lb_][i] for lb_ in LABELS}
            so = {"L_A": gsum[2 * i].double() @ QpA[i].double().T, "SxQ": Sx2[r:, r:],
                  "L_B": QpB[i].double().T @ gsum[2 * i + 1].double(), "HQ": H2["sampled"][r:, r:], "n_pos": n_pos}
            row = pair_stats(A.detach(), B.detach(), Sx2[:r, :r], {k_: v[:r, :r] for k_, v in H2.items()},
                             MA[i].to(dev), MB[i].to(dev), kf.scale(i), a.damp,
                             keep=(rr.setdefault(i, {}) if a.save_rr_dir else None), so=so)
            torch.cuda.synchronize(); tm.append(time.time() - ta)
            if i == 0:
                print(json.dumps({"event": "one_matrix", "sec": tm[0]}), flush=True)
            row.update(name=names[i], type=types[i])
            rows.append(row)
        del kf
        torch.cuda.empty_cache()
        step = int(ck["meta"]["step"])
        if a.save_rr_dir:
            os.makedirs(a.save_rr_dir, exist_ok=True)
            np.savez_compressed(os.path.join(a.save_rr_dir, f"{lb}_step{step}.npz"), names=np.array(names[:npair]),
                                **{f"{i}/{k}": v for i, d in rr.items() for k, v in d.items()})
        result["ckpts"][lb] = {"path": path, "step": step, "optimizer": get(cmd, "optimizer"),
                               "command": cmd, "eval_loss_recomputed": el, "momentum_source": mom_src,
                               "sec_eval": t_eval, "sec_per_ctx": float(np.mean(tp)),
                               "sec_per_matrix": float(np.mean(tm)), "sec_total": time.time() - tc, "rows": rows}
        print(json.dumps({"event": "ckpt_done", "ckpt": lb, "sec": time.time() - tc}), flush=True)
        json.dump(result, open(os.path.join(a.out_dir, "per_matrix.json"), "w"))
    result["sec_total"] = time.time() - t0
    json.dump(result, open(os.path.join(a.out_dir, "per_matrix.json"), "w"))
    summarize(a.out_dir)
    if a.append_summary_to:
        summarize_commute(a.out_dir, a.append_summary_to)
    print(json.dumps({"event": "done", "sec": result["sec_total"]}), flush=True)


METRICS = ("spread_C", "spread_Ct", "spread_Sigma", "spread_R", "kappa_C", "kappa_Ct", "kappa_Sigma", "kappa_R",
           "R2_Ct_on_Sigma", "slope_Ct_on_Sigma", "varshare_Sigma", "R2_diagCt_on_Sigma", "varshare_Sigma_diag",
           "offdiag_frac_R", "gap") + tuple(
    f"cos_{g}_p{p}" for g in ("actual", "balanced", "literal") for p in PS)


def _q(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "q25": float(np.quantile(x, 0.25)), "q75": float(np.quantile(x, 0.75)),
            "n": int(x.size)}


COMM = ("comm_p0.25", "comm_p0.5", "eigoverlap_P_C_k8", "eigoverlap_P_C_k32", "rank_P", "cos_dimuon_rcond",
        "comm_dimuon_rcond")
ABSDIFF = ("cosid_absdiff_p0.25", "cosid_absdiff_p0.5", "cosid_absdiff_dimuon")


def summarize_commute(out_dir, append_to):
    res = json.load(open(os.path.join(out_dir, "per_matrix.json")))
    L = ["", "######## Follow-up: commutation identity for the r-side conditioner's effect on the polar step",
         f"source: {os.path.join(out_dir, 'per_matrix.json')} (same 16 contexts; the merged-rule B128 checkpoint is the "
         "step listed below, since step 125 had rolled off)",
         "identity: M = Q P, P = (M Mᵀ)^½ (A) / (MᵀM)^½ (B); cos(polar(XM), polar(M)) = tr(polar(XP))/r;",
         "comm = ||XP - PX||_F / ||XP||_F; eigoverlap_k = mean over P's top-k eigvecs of max_j |<p_i, c_j>| over C's eigvecs",
         f"(reference for a random basis ≈ sqrt(2 ln r / r) = {np.sqrt(2 * np.log(256) / 256):.3f}); X = C^-p (actual gauge, "
         "damp 1e-4) or DiMuon's _conditioner diagonal (A: left, B: right, damping 1e-4) from the stored momentum.",
         "second order: Q = polar(M); step dA = -t O Q (dB = -t Q_B O); decrease(t, O) = t <L, O> - t²/2 tr(Oᵀ X O Y)/N with",
         "(notation of docs/notes/lora_effective_schedule.md §7: N = L, C = X, K = Y; O1 = polar(N), gain = ||N||_*/tr N)",
         "A: L = G_A Qᵀ, X = C_A (sampled-label H), Y = K = Q Sx Qᵀ; B: L = Q_Bᵀ G_B, X = Q_Bᵀ H Q_B, Y = C_B; G = sum-CE gradient",
         "(true labels) over the 16 contexts. O1 = polar(L) (maximises the linear term; sign convention: step is -O Q, so",
         "lin_ratio_O1 = <L,O1>/<L,I> >= 1 when <L,I> > 0); Okfac = polar(C_A^-½ P) (A) / polar(P C_B^-½) (B), the rotation",
         "polar(C^-½ M) applies; O2 = eigvecs of X (descending) onto eigvecs of Y (ascending), signs chosen to maximise <L,O>;",
         "dec_ratio_O = max_t decrease(O) / max_t decrease(I); comm_XY = ||XY - YX|| / ||XY||.", ""]
    summ = {}
    for lb, ck in res["ckpts"].items():
        rows = ck["rows"]
        types = [rw["type"] for rw in rows]
        L.append(f"=== {lb}: {ck['optimizer']} step {ck['step']}  eval_loss recomputed {ck['eval_loss_recomputed']:.6f}")
        summ[lb] = {}
        for side in ("A_true", "B"):
            sd = {}
            L.append(f"--- side {side}  (median [q25, q75]; by-type medians)")
            for m in ABSDIFF:
                v = [rw[side][m] for rw in rows]
                sd[m] = {"max": float(max(v)), "median": float(np.median(v))}
                L.append(f"  {m:22s} max {max(v):.2e}  median {np.median(v):.2e}")
            for m in ("cos_actual_p0.25", "cos_actual_p0.5") + COMM:
                v = [rw[side][m] for rw in rows]
                q = _q(v)
                sd[m] = {"all": q, **{t: _q([x for x, tt in zip(v, types) if tt == t]) for t in TYPES}}
                bt = " | ".join(f"{t.split('_')[0]} {sd[m][t]['median']:.4g}" for t in TYPES)
                L.append(f"  {m:22s} {q['median']:.4g} [{q['q25']:.4g}, {q['q75']:.4g}]   by type: {bt}")
            for nm, ck_, cs_ in (("C^-1/4", "comm_p0.25", "cos_actual_p0.25"), ("C^-1/2", "comm_p0.5", "cos_actual_p0.5"),
                                 ("dimuon", "comm_dimuon_rcond", "cos_dimuon_rcond")):
                rho, pv = spearmanr([rw[side][ck_] for rw in rows], [1 - rw[side][cs_] for rw in rows])
                sd[f"spearman_comm_vs_1mcos_{nm}"] = {"rho": float(rho), "p": float(pv)}
                L.append(f"  Spearman(comm, 1 - cos) X = {nm}: {rho:+.3f} (p = {pv:.2g})")
            summ[lb][side] = sd
        for side in ("so_A", "so_B"):
            if side not in rows[0]:
                continue
            sd = {}
            L.append(f"--- second order {side} (step -t O Q; K-FAC quadratic, sampled-label H; median [q25, q75]; by type)")
            fpos = float(np.mean([rw[side]["lin_I"] > 0 for rw in rows]))
            sd["frac_lin_I_positive"] = fpos
            L.append(f"  fraction of matrices with <G, Q> > 0 (momentum polar is a descent direction): {fpos:.3f}")
            for m in ("cos_O1", "lin_ratio_O1", "comm_XY", "cos_Okfac", "cos_O2", "dec_ratio_O1", "dec_ratio_Okfac",
                      "dec_ratio_O2"):
                v = np.array([rw[side][m] for rw in rows], float)
                ok = np.isfinite(v)
                q = _q(v[ok])
                sd[m] = {"all": q, **{t: _q(v[ok & (np.array(types) == t)]) for t in TYPES
                                       if (ok & (np.array(types) == t)).any()}}
                bt = " | ".join(f"{t.split('_')[0]} {sd[m][t]['median']:.4g}" for t in TYPES if t in sd[m])
                L.append(f"  {m:22s} {q['median']:.4g} [{q['q25']:.4g}, {q['q75']:.4g}]   by type: {bt}")
            summ[lb][side] = sd
        L.append("")
    json.dump(summ, open(os.path.join(out_dir, "commute_summary.json"), "w"), indent=1)
    txt = "\n".join(L)
    open(append_to, "a").write(txt + "\n")
    print(txt)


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
