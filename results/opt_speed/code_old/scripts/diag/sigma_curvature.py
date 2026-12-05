"""Curvature along the merged adapter's singular directions at LLM checkpoints: is h_i correlated with σ_i?

Per adapted module (scaling s, A: r x d_in, B: d_out x r), W = s B A = U Σ Vᵀ (U: d_out x r, V: d_in x r, from the
QR + r x r SVD of scripts/diag/rside_conditioning.py: B = Q_B R_B, Aᵀ = Q_A L_Aᵀ, R_B L_A = W' Σ Zᵀ, U = Q_B W',
V = Q_A Z). For the unit rank-1 weight direction E_i = u_i v_iᵀ, with x_t the module input and d_t = dℓ_t/dy_t the
gradient of token t's CE w.r.t. the module output (sum-CE backward, so d_t is per token):
    GN    h_i^GN   = (1/N) Σ_t (v_iᵀ x_t)² (u_iᵀ d_t)²             (labels sampled from the model, one per token:
                                                                  an unbiased draw of the exact Gauss-Newton form)
    K-FAC h_i^KFAC = [(1/N) Σ_t (v_iᵀ x_t)²] [(1/N) Σ_t (u_iᵀ d_t)²] = (v_iᵀ Sx v_i)(u_iᵀ H u_i) / N²
both from the same backward ("sampled"), and the same two with the data labels ("true", the empirical Fisher; the
true-label K-FAC is the quantity results/rside_conditioning/rr/*.npz gives as diag(A_true_Ct) diag(B_Ct) / σ²).
N = valid positions of the 16 held-out 2048-token contexts of rside_conditioning.py (same construction, same
documents). Only r-vectors per position are formed: the hooks project x_t onto V and d_t onto U.

Usage: python scripts/diag/sigma_curvature.py --ckpt label=/path/ckpt_stepN [...] --out_dir results/sigma_curvature
       python scripts/diag/sigma_curvature.py --summarize_only --out_dir results/sigma_curvature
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
from lora_playground.data import PackingCollator, pack_documents
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named

TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LABELS = ("true", "sampled")
RR_DIR = "results/rside_conditioning/rr"      # saved true-label K-FAC r x r data (cross-check)
TOP_FRAC = 0.1


class DirectionCurv(KFACFactors):
    """Per module i: px = x_t V_i at the forward (kept for the context's backwards), pd = d_t U_i at each backward;
    accumulates Sxd[i] = Σ px², Hd[lb][i] = Σ pd², GN[lb][i] = Σ px² pd² (float64 r-vectors) over valid positions."""

    def __init__(self, bare_model, names, V, U, dense=()):
        super().__init__(bare_model, names)
        n = len(names)
        self.V, self.U = V, U
        self.dense = set(dense)                 # modules that also get the dense d x d K-FAC factors (part 3)
        self.Sin, self.Sout = {}, {}            # Σ x xᵀ (input), Σ d dᵀ (output, sampled labels), float32
        self.px = [None] * n
        self.Sxd = [None] * n
        self.Hd = {lb: [None] * n for lb in LABELS}
        self.GN = {lb: [None] * n for lb in LABELS}
        self.cur, self.valid = None, None

    @staticmethod
    def _acc(lst, i, v):
        v = v.double().sum(0)
        lst[i] = v if lst[i] is None else lst[i].add_(v)

    def attach(self):
        for i, m in enumerate(self.mods):
            def fwd(mod, inp, out, i=i):
                xf = inp[0].detach().reshape(-1, inp[0].shape[-1])[self.valid].float()
                if i in self.dense:
                    g_ = xf.T @ xf
                    self.Sin[i] = g_ if i not in self.Sin else self.Sin[i].add_(g_)
                px = xf @ self.V[i]
                self.px[i] = px * px
                self._acc(self.Sxd, i, self.px[i])
                self.nx[i] += px.shape[0]
                if out.requires_grad:
                    out.register_hook(lambda g, i=i: self._bwd(i, g))
            self.handles.append(m.register_forward_hook(fwd))

    def _bwd(self, i, g):
        gf = g.detach().reshape(-1, g.shape[-1])[self.valid].float()
        if i in self.dense and self.cur == "sampled":
            g_ = gf.T @ gf
            self.Sout[i] = g_ if i not in self.Sout else self.Sout[i].add_(g_)
        pd = gf @ self.U[i]
        pd2 = pd * pd
        self._acc(self.Hd[self.cur], i, pd2)
        self._acc(self.GN[self.cur], i, self.px[i] * pd2)


def svd_dirs(A, B, s):
    """U (d_out x r), σ (r, descending), V (d_in x r) of s B A, float64, without forming d_out x d_in."""
    A, B = A.double(), B.double()
    QA, LAt = torch.linalg.qr(A.T)
    QB, RB = torch.linalg.qr(B)
    W, sig, Zt = torch.linalg.svd(RB @ LAt.T)
    return QB @ W, sig * s, QA @ Zt.T


def build_contexts(data_dir, S, n_ctx, doc_start, pad_id, dev):
    """Same construction as scripts/diag/rside_conditioning.py main(): eval-split documents packed into S-token
    slots, first n_ctx full slots."""
    ev = load_from_disk(os.path.join(data_dir, "eval"))
    docs, j, slots = [], doc_start, []
    while len(slots) < n_ctx + 1 and j < len(ev):
        docs.append({"input_ids": list(ev[j]["input_ids"])[:S], "prompt_len": int(ev[j]["prompt_len"])})
        j += 1
        if len(docs) % 8 == 0:
            slots = pack_documents(docs, S, pad_id)
    slots = pack_documents(docs, S, pad_id)[:n_ctx]
    pc = PackingCollator(seq_length=S, mask_dtype=torch.float32)
    ctx = [{k: v.to(dev) for k, v in pc([sl]).items()} for sl in slots]
    valid = [torch.arange(S, device=dev) < sum(sl["doc_lens"]) for sl in slots]
    return ctx, valid, [doc_start, j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[], help="label=/path/to/ckpt_stepN (repeatable)")
    ap.add_argument("--n_ctx", type=int, default=16)
    ap.add_argument("--ctx_doc_start", type=int, default=0)
    ap.add_argument("--max_pairs", type=int, default=0, help="debug: stats only for the first N pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p3_layers", default="3,11", help="part 3: layers whose 7 modules get the d-side test")
    ap.add_argument("--p3_ckpts", default="dimuon_b16_s1000,nystrom_k2048_b16_s9000", help="part 3: ckpt labels")
    ap.add_argument("--p3_types", default=",".join(TYPES))
    ap.add_argument("--p3_n_ctx", type=int, default=2, help="part 3: contexts for the exact-GN JVP probes")
    ap.add_argument("--p3_n_v", type=int, default=12)
    ap.add_argument("--p3_xcheck", type=int, default=6, help="part 3: directions u_i v_iᵀ per module for the JVP "
                    "cross-check of part 1's sampled-label h^GN (first module per layer)")
    ap.add_argument("--p4", action="store_true", help="part 4: effective preconditioning power on every matrix")
    ap.add_argument("--dense_save_pairs", default="", help="part 4: comma list of module patterns (e.g. "
                    "layers.3.self_attn.q_proj) whose dense K-FAC factors S_in, S_out are saved to --dense_save_dir")
    ap.add_argument("--dense_save_steps", default="", help="checkpoint steps at which --dense_save_pairs are saved")
    ap.add_argument("--dense_save_dir", default="")
    ap.add_argument("--summarize_only", action="store_true")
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
    names = [nm for _, _, nm in collect_lora_pairs_named(bare, "default")]
    npair = len(names) if a.max_pairs <= 0 else a.max_pairs
    types = [next(t for t in TYPES if f".{t}[" in nm) for nm in names]
    print(json.dumps({"event": "model", "pairs": len(names), "sec": time.time() - t0}), flush=True)
    pad = bare.config.pad_token_id if bare.config.pad_token_id is not None else 128001
    ctx, valid, ctx_docs = build_contexts(get(cmd0, "data_dir"), S, a.n_ctx, a.ctx_doc_start, pad, dev)
    n_pos = int(sum(v.sum().item() for v in valid))
    print(json.dumps({"event": "contexts", "n_ctx": len(ctx), "docs": ctx_docs, "positions": n_pos}), flush=True)

    meta = {"args": vars(a), "names": names[:npair], "types": types[:npair], "n_ctx": len(ctx), "positions": n_pos,
            "ctx_docs": ctx_docs, "ckpts": {}}
    for lb, path in ckpts:
        tc = time.time()
        ck = read_checkpoint(path, adapter_in_memory=True)
        for nm_, p_ in bare.named_parameters():        # base back to the run's bf16 (the previous ckpt's .float())
            if "lora_" not in nm_:
                p_.data = p_.data.to(torch.bfloat16)
        _load_adapter_state(bare, ck["adapter"])
        trip = collect_lora_pairs_named(bare, "default")
        assert [nm for _, _, nm in trip] == names
        A0 = trip[0][0]
        key0 = [k for k in ck["adapter"] if "layers.0.self_attn.q_proj.lora_A" in k][0]
        assert torch.equal(A0.detach().cpu().to(ck["adapter"][key0].dtype), ck["adapter"][key0]), "adapter not loaded"
        p3 = lb in a.p3_ckpts.split(",")
        p3_idx = [i for i, nm in enumerate(names) if p3 and types[i] in a.p3_types.split(",")
                  and any(f"layers.{L}." in nm for L in a.p3_layers.split(","))]
        mom, nys = {}, {}
        if p3_idx:
            pay = ck["payload"]
            for i in p3_idx:
                if pay.get("pair_state"):
                    mom[i] = (pay["pair_state"][i]["m_A"], pay["pair_state"][i]["m_B"])
                else:
                    st = pay["pytorch_state"]["state"]
                    mom[i] = (st[2 * i]["momentum"], st[2 * i + 1]["momentum"])
            if get(cmds[lb], "optimizer") == "kl-lowrank-polar-lora":
                nys = nystrom_metric(bare, path, ck, p3_idx)
        params = [p for A, B, _ in trip for p in (A, B)]
        for p in params:
            p.requires_grad_(True)
        opt4 = build_opt(bare, path, ck) if a.p4 else None
        bare.float()
        kf = DirectionCurv(bare, names, None, None, dense=sorted(set(p3_idx) | (set(range(npair)) if a.p4 else set())))
        Us, sigs, Vs = [], [], []
        for i, (A, B, _) in enumerate(trip):
            U, sig, V = svd_dirs(A.detach(), B.detach(), kf.scale(i))
            Us.append(U.float()), sigs.append(sig), Vs.append(V.float())
        kf.U, kf.V = Us, Vs
        gen = torch.Generator(device=dev).manual_seed(a.seed)
        kf.attach()
        tp, loss_sum, n_tgt, gsum = [], 0.0, 0, None
        for c, vmask in zip(ctx, valid):
            torch.cuda.synchronize(); ta = time.time()
            kf.valid = vmask
            lg = bare(**{k: v for k, v in c.items() if k != "labels"}).logits[:, :-1].float()
            m = c["labels"][:, 1:] != -100
            lg, y = lg[m], c["labels"][:, 1:][m]
            kf.cur = "true"
            lt = F.cross_entropy(lg, y, reduction="sum")
            loss_sum += lt.item()
            n_tgt += int(y.numel())
            gt = torch.autograd.grad(lt, params, retain_graph=True)
            if a.p4:
                gsum = [g.float() for g in gt] if gsum is None else [x.add_(g.float()) for x, g in zip(gsum, gt)]
            del gt
            kf.cur = "sampled"
            torch.autograd.grad(F.cross_entropy(lg, sample_labels(lg, gen), reduction="sum"), params)
            del lg, lt
            torch.cuda.synchronize(); tp.append(time.time() - ta)
        kf.detach()
        for p in params:
            p.requires_grad_(False)
        assert len(set(kf.nx)) == 1 and kf.nx[0] == n_pos, kf.nx[:3]
        step = int(ck["meta"]["step"])
        if p3_idx:
            tq = time.time()
            p3 = part3(bare, trip, kf, p3_idx, names, types, mom, nys, ctx[: a.p3_n_ctx], a.p3_n_v, n_pos,
                       Us, sigs, Vs, a.p3_xcheck, a.p3_layers.split(","))
            p3.update(ckpt=lb, step=step, optimizer=get(cmds[lb], "optimizer"), sec=time.time() - tq)
            json.dump(p3, open(os.path.join(a.out_dir, f"p3_{lb}_step{step}.json"), "w"), indent=1)
            print(json.dumps({"event": "p3_done", "ckpt": lb, "sec": p3["sec"]}), flush=True)
        if a.p4:
            tq = time.time()
            save = {}
            if a.dense_save_pairs and str(step) in a.dense_save_steps.split(","):
                from lora_playground.persist_probe import _match
                save = {i: nm for i, nm in enumerate(names) for pat in a.dense_save_pairs.split(",")
                        if _match(nm, pat)}
                assert len(save) == len(a.dense_save_pairs.split(",")), save
            part4(opt4[0], opt4[1], params, gsum, n_tgt, kf, npair, n_pos,
                  os.path.join(a.out_dir, f"p4_{lb}_step{step}.npz"), save=save,
                  save_path=os.path.join(a.dense_save_dir, f"dense_{lb}_step{step}.pt"))
            del opt4, gsum
            torch.cuda.empty_cache()
            print(json.dumps({"event": "p4_done", "ckpt": lb, "sec": time.time() - tq}), flush=True)
        arr = {"sigma": torch.stack(sigs[:npair])}
        sx = torch.stack(kf.Sxd[:npair]) / n_pos
        for lb_ in LABELS:
            hd = torch.stack(kf.Hd[lb_][:npair]) / n_pos
            arr[f"gn_{lb_}"] = torch.stack(kf.GN[lb_][:npair]) / n_pos
            arr[f"kfac_{lb_}"] = sx * hd
            arr[f"uHu_{lb_}"] = hd
        arr["vSv"] = sx
        arr = {k: v.cpu().numpy() for k, v in arr.items()}
        np.savez_compressed(os.path.join(a.out_dir, f"llm_{lb}_step{step}.npz"), names=np.array(names[:npair]), **arr)
        # cross-check against the saved rside data: σ equal, true-label K-FAC ∝ diag(A_true_Ct) diag(B_Ct) / σ²
        xc = {}
        rr = os.path.join(RR_DIR, f"{lb}_step{step}.npz")
        if os.path.exists(rr):
            d = np.load(rr)
            sd = np.stack([d[f"{i}/sigma"] for i in range(npair)])
            hk = np.stack([np.diag(d[f"{i}/A_true_Ct"]) * np.diag(d[f"{i}/B_Ct"]) / d[f"{i}/sigma"] ** 2
                           for i in range(npair)])
            xc = {"rr_file": rr, "sigma_max_reldiff": float(np.max(np.abs(sd - arr["sigma"]) / sd)),
                  "kfac_true_spearman_vs_rr_min": float(min(spearmanr(hk[i], arr["kfac_true"][i])[0]
                                                            for i in range(npair)))}
        meta["ckpts"][lb] = {"path": path, "step": step, "optimizer": get(cmds[lb], "optimizer"),
                             "command": cmds[lb], "ctx_loss_true": loss_sum / n_tgt, "target_tokens": n_tgt,
                             "sec_per_ctx": float(np.mean(tp)), "sec_total": time.time() - tc,
                             "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "crosscheck": xc}
        print(json.dumps({"event": "ckpt_done", "ckpt": lb, **{k: v for k, v in meta["ckpts"][lb].items()
                                                               if k != "command"}}), flush=True)
        del kf
        torch.cuda.empty_cache()
        json.dump(meta, open(os.path.join(a.out_dir, "llm_meta.json"), "w"), indent=1)
    meta["sec_total"] = time.time() - t0
    json.dump(meta, open(os.path.join(a.out_dir, "llm_meta.json"), "w"), indent=1)
    summarize(a.out_dir)


def nystrom_metric(bare, path, ck, idx):
    """The d-side metric kl-lowrank-polar-lora applies at the step after this checkpoint, per pair i in idx and side
    (A: Q̂ on d_in, B: P̂ on d_out): (D, U, K) with Q̂ = D^1/2 (I + U (K - I) Uᵀ) D^1/2, D = _rdinv(Q)^-2, read from a
    real optimizer built from the run's command with the checkpoint applied (scripts/diag/metric_vs_truth.used_state)."""
    from metric_vs_truth import run_args, used_state
    from lora_playground.checkpoint import apply_checkpoint
    from lora_playground.train import build_optimizer_from_args, resolve_effective_optimizer
    ra, _ = run_args(path)
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, None, None)
    assert type(opt).__name__ == "LowRankCurvatureWhitenLoRA", type(opt)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    used = used_state(opt, idx)
    out = {k: dict(D=v[0], U=v[1], K=v[2], nref=v[3], delta=float(opt.delta)) for k, v in used.items()}
    del opt
    torch.cuda.empty_cache()
    return out


def build_opt(bare, path, ck):
    """The run's real optimizer (built from its command, compile off) with the checkpoint applied; (opt, run args)."""
    from metric_vs_truth import run_args
    from lora_playground.checkpoint import apply_checkpoint
    from lora_playground.train import build_optimizer_from_args, resolve_effective_optimizer
    ra, _ = run_args(path)
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, None, None)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    return opt, ra


LAM_FLOOR = 1e-6          # part 4: eigenvalues below LAM_FLOOR * lam_max excluded (fp32 eigh of fp32-accumulated S)


def pp_fit(lam, g, d, floor=LAM_FLOOR):
    """gamma, R² of log g_j = gamma log lam_j + c; p, R² of log(d_j/g_j) = -2p log lam_j + c' (OLS over the
    eigendirections with lam_j > floor lam_max and g_j, d_j > 0); gm2p = gamma - 2p = slope of log d on log lam."""
    lam, g, d = (np.asarray(x, float) for x in (lam, g, d))
    m = (lam > floor * lam.max()) & (g > 0) & (d > 0)
    x = np.log(lam[m])

    def ols(y):
        xc, yc = x - x.mean(), y - y.mean()
        b = (xc * yc).sum() / (xc * xc).sum()
        return float(b), float((xc * yc).sum() ** 2 / ((xc * xc).sum() * (yc * yc).sum()))
    gam, r2g = ols(np.log(g[m]))
    slope, r2p = ols(np.log(d[m] / g[m]))
    return dict(gamma=gam, r2_gamma=r2g, p=-slope / 2, r2_p=r2p, gm2p=gam + slope, n=int(m.sum()), d=int(lam.size))


def part4(opt, ra, params, gsum, n_tgt, kf, npair, n_pos, out_path, save=None, save_path=None):
    """Effective preconditioning power. G = held-out factor gradient (true labels, token mean over the 16 contexts);
    Δ = the optimizer's realized factor step from the checkpoint state with p.grad = G (the run's clip, lr = the run's
    base lr so a decayed schedule does not zero it, weight decay 0), params restored afterwards. Per pair and side:
    eigvecs v_j / eigvals lam_j of the dense K-FAC factor (A: S_in, B: S_out sampled labels), g_j = ||G v_j||²,
    d_j = ||Δ v_j||² (A: G_A v_j, r-vector; B: v_jᵀ G_B)."""
    saved = [p.detach().clone() for p in params]
    G = [g / n_tgt for g in gsum]
    for p, g in zip(params, G):
        p.grad = g.to(p.dtype).clone()
    clip = float(torch.nn.utils.clip_grad_norm_(params, ra.max_grad_norm)) if ra.max_grad_norm > 0 else None
    for gr in opt.param_groups:
        gr["lr"] = ra.lr
        if "weight_decay" in gr:
            gr["weight_decay"] = 0.0
    opt.step()
    with torch.no_grad():
        D = [p.detach().float() - s.float() for p, s in zip(params, saved)]
        for p, s in zip(params, saved):
            p.copy_(s)
            p.grad = None
    arr, dense = {}, {}
    for i in range(npair):
        Sin, Sout = kf.Sin.pop(i) / n_pos, kf.Sout.pop(i) / n_pos
        if save and i in save:              # dense K-FAC factors of selected pairs (A: S_in, B: S_out sampled)
            dense[save[i]] = {"S_in": Sin.cpu(), "S_out": Sout.cpu()}
        for side, S, Gm, Dm in (("A", Sin, G[2 * i], D[2 * i]), ("B", Sout, G[2 * i + 1].T, D[2 * i + 1].T)):
            lam, E = torch.linalg.eigh(0.5 * (S + S.T))
            arr[f"{i}/lam_{side}"] = lam.cpu().numpy()
            arr[f"{i}/g_{side}"] = (Gm.float() @ E).pow(2).sum(0).cpu().numpy()
            arr[f"{i}/d_{side}"] = (Dm @ E).pow(2).sum(0).cpu().numpy()
            del E
        del Sin, Sout
    if dense:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(dense, save_path)
    np.savez_compressed(out_path, clip_total_norm=np.array(clip if clip is not None else np.nan),
                        step_norm=np.array(sum(x.pow(2).sum().item() for x in D) ** 0.5), **arr)


def part3(bare, trip, kf, idx, names, types, mom, nys, ctx, n_v, n_pos, Us, sigs, Vs, n_xc, layers):
    """d-side test (scripts/diag/kfac_side_curv.d_side_test) per module and factor, predictors of the exact GN
    curvature h(u vᵀ) for v over eigvecs of the dense K-FAC factor S (A: S_in = mean x xᵀ; B: S_out = mean d dᵀ,
    sampled labels): vSv (dense K-FAC), kfac_diag (vᵀ diag(S) v), mom_energy (DiMuon's momentum-energy diagonal: column
    energies of M_A / row energies of M_B), and on a kl-lowrank-polar-lora checkpoint nys (vᵀ Q̂ v, the applied
    diag + rank-k metric) and nys_diag (vᵀ D v, its diagonal alone). Plus the subspace overlap of Nystrom's U with the
    top-k eigvecs of S (raw, and whitened by D as U is estimated in D-whitened coordinates), and a JVP cross-check of
    part 1's sampled-label h^GN along u_i v_iᵀ."""
    import kfac_side_curv as ksc
    dev = ctx[0]["input_ids"].device
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    pname = {id(p): nm for nm, p in bare.named_parameters()}
    rows, xc = [], []
    first = {L: min(i for i in idx if f"layers.{L}." in names[i]) for L in layers}
    for i in idx:
        A, B, name = trip[i]
        s = kf.scale(i)
        Sin, Sout = kf.Sin[i] / n_pos, kf.Sout[i] / n_pos
        Af, Bf = A.detach().float(), B.detach().float()
        MA, MB = (m.to(dev).float() for m in mom[i])
        for fac in ("A", "B"):
            S, F, P = (Sin, Bf.T @ Sout @ Bf, A) if fac == "A" else (Sout, Af @ Sin @ Af.T, B)
            lam, E = torch.linalg.eigh(0.5 * (S + S.T))
            lam = lam.clamp_min(0)
            dg = S.diagonal().clone()
            me = MA.pow(2).sum(0) if fac == "A" else MB.pow(2).sum(1)
            preds = {"kfac_diag": lambda v, dg=dg: (v * v * dg).sum().item(),
                     "mom_energy": lambda v, me=me: (v * v * me).sum().item()}
            rec = dict(i=i, name=name, type=types[i], factor=fac, d=S.shape[0])
            if (i, fac) in nys:
                D, U, K = (x.to(dev).float() if x is not None else None for x in
                           (nys[(i, fac)]["D"], nys[(i, fac)]["U"], nys[(i, fac)]["K"]))
                sq = D.sqrt()

                def q_nys(v, sq=sq, U=U, K=K):
                    w = sq * v
                    z = U.T @ w
                    return ((w * w).sum() + (z * z * (K - 1)).sum()).item()
                preds["nys"] = q_nys
                preds["nys_diag"] = lambda v, D=D: (v * v * D).sum().item()
                k = U.shape[1]
                Sw = S / sq[:, None] / sq[None, :]
                _, Ew = torch.linalg.eigh(0.5 * (Sw + Sw.T))
                rec["nys_overlap"] = dict(k=k, nref=nys[(i, fac)]["nref"], frac_K_gt1=(K > 1).float().mean().item(),
                                          raw=ksc.subspace_overlap(U, E[:, -k:]),
                                          whitened=ksc.subspace_overlap(U, Ew[:, -k:]))
            h = ksc.h_exact_fn(bare, [pname[id(P)]], P, fac, ctx, ntok)
            fits, probes = ksc.d_side_test(h, F, lam, E, preds, n_v)
            rec.update(d_side=fits, probes=probes)
            rows.append(rec)
            print(json.dumps({"event": "p3_module", "i": i, "fac": fac,
                              "fits": {k_: (round(v["corr"], 3), round(v["slope"], 3)) for k_, v in fits.items()},
                              **({"overlap": rec["nys_overlap"]["raw"]["msq_cos"],
                                  "overlap_w": rec["nys_overlap"]["whitened"]["msq_cos"]} if "nys_overlap" in rec
                                 else {})}), flush=True)
        if i in first.values() and n_xc > 0:           # part-1 cross-check: dA = (sB)⁺ u_j v_jᵀ moves W by u_j v_jᵀ
            h = ksc.h_exact_fn(bare, [pname[id(A)]], A, "A", ctx, ntok)
            Bp = torch.linalg.pinv(s * B.detach().double())
            r = sigs[i].shape[0]
            for j in torch.linspace(0, r - 1, n_xc).round().long().tolist():
                uu = (Bp @ Us[i][:, j].double()).float()
                xc.append(dict(i=i, name=name, j=j, sigma=sigs[i][j].item(), h_jvp=h(uu, Vs[i][:, j])))
        del Sin, Sout
    return dict(n_ctx=len(ctx), ntok=ntok, rows=rows, xcheck=xc)


def _q(x):
    x = np.asarray(x, float)
    return float(np.median(x)), float(np.quantile(x, 0.25)), float(np.quantile(x, 0.75))


def per_matrix(sig, h, h2=None):
    """Spearman(σ, h); mean h over the top / bottom TOP_FRAC of directions by σ, ratio; Spearman(h, h2)."""
    k = max(1, int(round(TOP_FRAC * len(sig))))
    o = np.argsort(sig)
    out = {"rho": spearmanr(sig, h)[0], "ratio": h[o[-k:]].mean() / h[o[:k]].mean()}
    if h2 is not None:
        out["rho_h2"] = spearmanr(h, h2)[0]
    return out


def summarize(out_dir):
    meta = json.load(open(os.path.join(out_dir, "llm_meta.json")))
    types = np.array(meta["types"])
    L = [f"PART 1 (LLM, Llama-3.2-1B r256 OpenMath): curvature along W's singular directions u_i v_iᵀ "
         f"(scripts/diag/sigma_curvature.py)",
         f"contexts: {meta['n_ctx']} x 2048-token eval-split slots, docs {meta['ctx_docs']}, {meta['positions']} "
         f"positions (same as scripts/diag/rside_conditioning.py)",
         "h^GN_i = mean_t (v_iᵀx_t)²(u_iᵀd_t)²; h^KFAC_i = mean_t (v_iᵀx_t)² · mean_t (u_iᵀd_t)²; d_t from labels "
         "sampled from the model (one per token) unless marked 'true' (data labels, empirical Fisher)",
         "ρ(σ,h) = Spearman over the r = 256 directions of one matrix; top/bot = mean h over the 10% largest-σ "
         "directions / mean h over the 10% smallest; ρ(GN,KFAC) = Spearman(h^GN, h^KFAC) over directions",
         "cells: median [q25, q75] over 112 matrices; by-type rows: median per module type", ""]
    summ = {}
    for lb, ck in meta["ckpts"].items():
        d = np.load(os.path.join(out_dir, f"llm_{lb}_step{ck['step']}.npz"))
        n = d["sigma"].shape[0]
        rows = {}
        for key, h, h2 in (("GN", d["gn_sampled"], d["kfac_sampled"]), ("KFAC", d["kfac_sampled"], None),
                           ("GN_true", d["gn_true"], d["kfac_true"]), ("KFAC_true", d["kfac_true"], None)):
            rows[key] = [per_matrix(d["sigma"][i], h[i], None if h2 is None else h2[i]) for i in range(n)]
        xc = ck.get("crosscheck", {})
        L.append(f"=== {lb}: {ck['optimizer']} step {ck['step']}  (context CE {ck['ctx_loss_true']:.5f}; "
                 f"{ck['sec_per_ctx']:.2f} s/ctx)")
        if xc:
            L.append(f"  cross-check vs {xc['rr_file']}: max rel |Δσ| {xc['sigma_max_reldiff']:.1e}; min over matrices "
                     f"of Spearman(h^KFAC_true, saved diag(A_true_Ct)diag(B_Ct)/σ²) = "
                     f"{xc['kfac_true_spearman_vs_rr_min']:.4f}")
        L.append(f"  {'quantity':16s} {'all':>26s}   " + " | ".join(t.split('_')[0] for t in TYPES))
        s_ck = {}
        for key, rws in rows.items():
            for stat, nm in (("rho", "ρ(σ,h)"), ("ratio", "top/bot"), ("rho_h2", "ρ(GN,KFAC)")):
                if stat not in rws[0]:
                    continue
                v = np.array([rw[stat] for rw in rws])
                q = _q(v)
                bt = {t: float(np.median(v[types[:n] == t])) for t in TYPES}
                s_ck[f"{key}/{stat}"] = {"median": q[0], "q25": q[1], "q75": q[2], "by_type": bt,
                                         "frac_positive" if stat != "ratio" else "frac_gt1":
                                             float(np.mean(v > (0 if stat != "ratio" else 1)))}
                fmt = "{:+.3f}" if stat != "ratio" else "{:.3g}"
                L.append(f"  {key + ' ' + nm:16s} " + (fmt.format(q[0]) + " [" + fmt.format(q[1]) + ", "
                                                      + fmt.format(q[2]) + "]").rjust(26) + "   "
                         + " | ".join(fmt.format(bt[t]) for t in TYPES))
        summ[lb] = {"step": ck["step"], "optimizer": ck["optimizer"], "path": ck["path"], "stats": s_ck}
        L.append("")
    json.dump(summ, open(os.path.join(out_dir, "llm_summary.json"), "w"), indent=1)
    L += summarize_p3(out_dir, meta)
    L += summarize_p4(out_dir, meta)
    txt = "\n".join(L)
    open(os.path.join(out_dir, "llm_summary.txt"), "w").write(txt + "\n")
    print(txt)


P3_PREDS = ("vSv", "kfac_diag", "mom_energy", "nys", "nys_diag")


def summarize_p3(out_dir, meta):
    import glob
    files = sorted(glob.glob(os.path.join(out_dir, "p3_*.json")))
    if not files:
        return []
    L = ["PART 3 (LLM): d-side predictors of the exact GN curvature (scripts/diag/kfac_side_curv.d_side_test via "
         "sigma_curvature.part3)",
         "probe: factor step dA = u vᵀ (side A, v ∈ R^d_in) / dB = v uᵀ (side B, v ∈ R^d_out), u = top / median eigvec of "
         "the other side's r x r K-FAC factor, v over ~15 log-spaced eigvecs of the dense d-side K-FAC factor S",
         "(A: S_in = mean x xᵀ; B: S_out = mean d dᵀ, sampled labels; 16 contexts); h = exact token-mean GN by JVP "
         "(full softmax expectation) on the first contexts.",
         "predictors vᵀMv: vSv = dense K-FAC S; kfac_diag = diag(S); mom_energy = DiMuon momentum-energy diagonal "
         "(column energies of M_A / row energies of M_B, this checkpoint's momentum);",
         "nys = Nystrom's applied metric D^1/2 (I + U(K-I)Uᵀ) D^1/2 (Q̂ on A, P̂ on B); nys_diag = its diagonal D alone.",
         "corr = Pearson(log h, log vᵀMv), slope = OLS slope of log h on log vᵀMv, both centred within each u "
         "(2 u x ~15 v probes per module-side); cells: median over the modules of that type (layers "
         f"{meta['args'].get('p3_layers')}), 'all' = median over all module-sides of that side", ""]
    for f in files:
        p3 = json.load(open(f))
        rows = p3["rows"]
        L.append(f"=== {p3['ckpt']}: {p3['optimizer']} step {p3['step']}  ({p3['n_ctx']} JVP contexts, {p3['ntok']} "
                 f"tokens; {p3['sec']:.0f} s)")
        preds = [q for q in P3_PREDS if q in rows[0]["d_side"]]
        for side in ("A", "B"):
            rs = [rw for rw in rows if rw["factor"] == side]
            L.append(f"--- side {side} ({'input, S_in' if side == 'A' else 'output, S_out'})   corr / slope   "
                     "[bottom-half-of-spectrum slope]")
            L.append(f"  {'type':10s} " + " | ".join(f"{q:>24s}" for q in preds))
            for t in TYPES + ("all",):
                sel = [rw for rw in rs if t == "all" or rw["type"] == t]
                if not sel:
                    continue
                cells = []
                for q in preds:
                    c = np.median([rw["d_side"][q]["corr"] for rw in sel])
                    sl = np.median([rw["d_side"][q]["slope"] for rw in sel])
                    sb = [rw["d_side"][q]["slope_bottom_half"] for rw in sel if rw["d_side"][q]["slope_bottom_half"]
                          is not None]
                    cells.append(f"{c:+.3f} / {sl:+.3f} [{np.median(sb):+.2f}]")
                L.append(f"  {t.split('_')[0]:10s} " + " | ".join(f"{x:>24s}" for x in cells))
            ov = [rw for rw in rs if "nys_overlap" in rw]
            if ov:
                L.append(f"  Nystrom U vs top-k eigvecs of S (mean cos² | median principal cos; random = k/d):")
                for t in TYPES:
                    sel = [rw for rw in ov if rw["type"] == t]
                    if not sel:
                        continue
                    o = sel[0]["nys_overlap"]
                    raw = np.median([rw["nys_overlap"]["raw"]["msq_cos"] for rw in sel])
                    wh = np.median([rw["nys_overlap"]["whitened"]["msq_cos"] for rw in sel])
                    rawc = np.median([rw["nys_overlap"]["raw"]["median_cos"] for rw in sel])
                    whc = np.median([rw["nys_overlap"]["whitened"]["median_cos"] for rw in sel])
                    fk = np.median([rw["nys_overlap"]["frac_K_gt1"] for rw in sel])
                    L.append(f"    {t.split('_')[0]:6s} k {o['k']:5d} / d {sel[0]['d']:5d} (random {o['raw']['random']:.3f}): "
                             f"raw S {raw:.3f} | {rawc:.3f};  D-whitened S {wh:.3f} | {whc:.3f};  frac K>1 {fk:.2f}")
        xc = p3.get("xcheck", [])
        if xc:
            ck = meta["ckpts"][p3["ckpt"]]
            d = np.load(os.path.join(out_dir, f"llm_{p3['ckpt']}_step{ck['step']}.npz"))
            hs = np.array([d["gn_sampled"][x["i"]][x["j"]] for x in xc])
            hj = np.array([x["h_jvp"] for x in xc])
            rat = hs / hj * meta["positions"] / ck["target_tokens"]       # both per target token
            L.append(f"  part-1 cross-check, {len(xc)} directions u_jv_jᵀ (exact JVP GN on the {p3['n_ctx']} contexts vs "
                     f"sampled-label h^GN on all 16, both per target token): ratio median {np.median(rat):.3f} "
                     f"[min {rat.min():.3f}, max {rat.max():.3f}], Spearman over directions "
                     f"{spearmanr(hs, hj)[0]:+.3f}")
        L.append("")
    return L


def summarize_p4(out_dir, meta):
    import glob
    files = sorted(glob.glob(os.path.join(out_dir, "p4_*.npz")))
    if not files:
        return []
    L = ["PART 4 (LLM): effective preconditioning power (sigma_curvature.part4)",
         "per matrix and side: v_j, lam_j = eigvecs / eigvals of the dense K-FAC factor (A: S_in = mean x xᵀ; B: S_out = "
         "mean d dᵀ, sampled labels; 16 contexts); g_j = ||G v_j||² with G the held-out factor gradient (true labels, "
         "token mean, 16 contexts);",
         "d_j = ||Δ v_j||² with Δ the optimizer's realized factor step from the checkpoint state fed G (real optimizer, "
         "run's clip, lr = run base lr, wd 0). OLS over eigvecs with lam > 1e-6 lam_max:",
         "log g = γ log lam + c;  log(d/g) = -2p log lam + c';  γ-2p = slope of log d on log lam. Cells: median over the "
         "16 matrices of a type [R²γ, R²p medians].",
         "prediction: sign ρ(σ, h^GN) (part 1, sampled labels) = sign(γ-2p), per side and with (γ-2p)_A + (γ-2p)_B per "
         "matrix; reported as the fraction of the 112 matrices agreeing and Spearman over matrices.", ""]
    types = np.array(meta["types"])
    for f in files:
        lb = os.path.basename(f)[3:].rsplit("_step", 1)[0]
        ck = meta["ckpts"][lb]
        d = np.load(f)
        n = len(meta["names"])
        fits = {(i, s_): pp_fit(d[f"{i}/lam_{s_}"], d[f"{i}/g_{s_}"], d[f"{i}/d_{s_}"]) for i in range(n)
                for s_ in "AB"}
        L.append(f"=== {lb}: {ck['optimizer']} step {ck['step']}  (step ‖Δ‖ {float(d['step_norm']):.3g}; total grad "
                 f"norm before clip {float(d['clip_total_norm']):.3g})")
        L.append(f"  {'type':6s} | {'γA':>6s} {'pA':>6s} {'(γ-2p)A':>8s} [R²γ R²p] | {'γB':>6s} {'pB':>6s} "
                 f"{'(γ-2p)B':>8s} [R²γ R²p] | ρ(σ,h^GN)")
        rho = None
        lf = os.path.join(out_dir, f"llm_{lb}_step{ck['step']}.npz")
        if os.path.exists(lf):
            dl = np.load(lf)
            rho = np.array([spearmanr(dl["sigma"][i], dl["gn_sampled"][i])[0] for i in range(n)])
        for t in TYPES + ("all",):
            sel = [i for i in range(n) if t == "all" or types[i] == t]
            cells = []
            for s_ in "AB":
                med = lambda k: np.median([fits[(i, s_)][k] for i in sel])
                cells.append(f"{med('gamma'):+6.2f} {med('p'):+6.2f} {med('gm2p'):+8.2f} [{med('r2_gamma'):.2f} "
                             f"{med('r2_p'):.2f}]")
            r_ = f"{np.median(rho[sel]):+.2f}" if rho is not None else ""
            L.append(f"  {t.split('_')[0]:6s} | " + " | ".join(cells) + f" | {r_}")
        if rho is not None:
            for nm, v in (("A", [fits[(i, 'A')]["gm2p"] for i in range(n)]),
                          ("B", [fits[(i, 'B')]["gm2p"] for i in range(n)]),
                          ("A+B", [fits[(i, 'A')]["gm2p"] + fits[(i, 'B')]["gm2p"] for i in range(n)])):
                v = np.array(v)
                L.append(f"  prediction, side {nm:3s}: sign agreement {np.mean(np.sign(v) == np.sign(rho)):.3f} "
                         f"(sign(ρ) > 0 in {np.mean(rho > 0):.2f}, γ-2p > 0 in {np.mean(v > 0):.2f}); Spearman(ρ, γ-2p) "
                         f"{spearmanr(rho, v)[0]:+.3f}")
        L.append("")
    return L


if __name__ == "__main__":
    main()
