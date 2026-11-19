"""Per-singular-direction gradient SNR along a dimuon_mfro run in the CE LoRA toy (sweep G): premise check for an
SNR-filtered r side (the filter arms were not run; the line was parked).

Subcommands
  probe    sigma_i vs exact SNR_i per singular direction of W_k = s B_k A_k along a dimuon_mfro run (mg.Toy, prod mode,
           seed 0, tuned lr), at t/T in PROBE_FRACS. Per direction i (u_i, v_i the left / right singular vectors):
             signal_i^L = <u_i^T g1, u_i^T g2>      (g1, g2 = population gradients w.r.t. the merged weight from two
                                                     independent halves of N_POP fresh x with exact soft labels p*(x);
                                                     the cross product is unbiased for |u_i^T gbar|^2)
             noise_i^L  = mean_k |u_i^T (G_k - gbar)|^2   (G_k = minibatch gradient at the run's batch size B*m, K_MB
                                                     independent minibatches from a probe generator; gbar = (g1+g2)/2)
             SNR_i^L = signal_i^L / noise_i^L; the right side uses v_i (G v_i).
           Spearman(sigma_i, SNR_i) over the r directions, per pair and time, left and right.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_snrfilter.py probe --B 128 --out <jsonl>
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn

import ce_mgd as mg
import lora_teacher_ce as ce

LR_STAR = {128: 0.55, 16: 0.18}       # dimuon_mfro grid best per B (radius_runs_G.jsonl; lora_teacher_ce_gamma_cos.LR_STAR)
PROBE_FRACS = (0.01, 0.05, 0.25, 0.5, 0.75, 1.0)
N_POP = 1 << 17                       # population examples per probe (two halves of 65536)
K_MB = 32                             # independent minibatches per probe
PROBE_SEED = 13_000_000


def spearman(x, y):
    rx = torch.argsort(torch.argsort(x)).double()
    ry = torch.argsort(torch.argsort(y)).double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-300))


def merged_grads(pb, M1, M2, x, p=None, y=None):
    """Gradient of the mean CE w.r.t. the merged weights (M1, M2): soft labels p (population) or hard labels y."""
    M1 = M1.detach().requires_grad_()
    M2 = M2.detach().requires_grad_()
    logits = (x @ M1.T) @ M2.T + pb["b"][None, :]
    if p is not None:
        L = -(p * torch.log_softmax(logits, -1)).sum(-1).mean()
    else:
        L = nn.functional.cross_entropy(logits, y)
    return [g.detach() for g in torch.autograd.grad(L, [M1, M2])]


def pop_grad(pb, a_, M1, M2, n, g, chunk=16384):
    acc = None
    for s0 in range(0, n, chunk):
        x, p = ce.sample(pb, a_, min(chunk, n - s0), g, pb["W1"].device)
        gr = merged_grads(pb, M1, M2, x, p=p)
        w = x.shape[0] / n
        acc = [w * u for u in gr] if acc is None else [a + w * u for a, u in zip(acc, gr)]
    return acc


def snr_probe(tt, st, step, B, j=0):
    """Per pair k: sigma, signal / noise / SNR along u_i and v_i (module docstring) of cell j of the mg.Toy state st."""
    pb, a_ = tt.pb, tt.a_
    A1, A2, B1, B2 = [p[j].double() for p in st[:4]]
    M1 = (tt.pb["W1"].double() + tt.scale * B1 @ A1).float()
    M2 = (tt.pb["W2"].double() + tt.scale * B2 @ A2).float()
    g = torch.Generator(device=tt.dev).manual_seed(PROBE_SEED + step)
    g1 = pop_grad(pb, a_, M1, M2, N_POP // 2, g)
    g2 = pop_grad(pb, a_, M1, M2, N_POP // 2, g)
    gbar = [(u + v) / 2 for u, v in zip(g1, g2)]
    out = dict(step=step, frac=step / tt.T, B=B)
    sv = []
    for k, (A, Bm) in enumerate(((A1, B1), (A2, B2))):
        QB, RB, QA, RA, u, S, v = mg.svd_factors(A.unsqueeze(0), Bm.unsqueeze(0), tt.scale)
        sv.append(((QB @ u)[0].float(), (QA @ v)[0].float(), S[0]))
    noise = [[torch.zeros(a_.r, device=tt.dev, dtype=torch.float64) for _ in range(2)] for _ in range(2)]
    for _ in range(K_MB):
        x, p = ce.sample(pb, a_, tt.n, g, tt.dev)
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        G = merged_grads(pb, M1, M2, x, y=y)
        for k in range(2):
            U, Vv, _ = sv[k]
            E = (G[k] - gbar[k]).double()
            noise[k][0] += ((U.double().T @ E) ** 2).sum(1) / K_MB
            noise[k][1] += ((E @ Vv.double()) ** 2).sum(0) / K_MB
    for k in range(2):
        U, Vv, S = sv[k]
        U, Vv = U.double(), Vv.double()
        sigL = ((U.T @ g1[k].double()) * (U.T @ g2[k].double())).sum(1)
        sigR = ((g1[k].double() @ Vv) * (g2[k].double() @ Vv)).sum(0)
        snrL, snrR = sigL / noise[k][0], sigR / noise[k][1]
        out[f"m{k + 1}"] = dict(
            sigma=S.tolist(), sig_L=sigL.tolist(), noise_L=noise[k][0].tolist(), snr_L=snrL.tolist(),
            sig_R=sigR.tolist(), noise_R=noise[k][1].tolist(), snr_R=snrR.tolist(),
            rho_L=spearman(S.cpu(), snrL.cpu()), rho_R=spearman(S.cpu(), snrR.cpu()),
            rho_sigL=spearman(S.cpu(), sigL.cpu()), rho_noiseL=spearman(S.cpu(), noise[k][0].cpu()),
            rho_sigR=spearman(S.cpu(), sigR.cpu()), rho_noiseR=spearman(S.cpu(), noise[k][1].cpu()),
            gbar_fro2=float(gbar[k].double().pow(2).sum()), noise_fro2_total=float(
                noise[k][0].sum()))
    return out


@torch.no_grad()
def cmd_probe(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    from ce_rng_device_check import fingerprint
    fp = fingerprint()
    B = a.B
    a_ = mg.g_namespace()
    tt = mg.Toy([a.seed], B, LR_STAR[B], arm="base", mode="prod", a_=a_)
    rec = {max(1, int(round(f * tt.T))) for f in PROBE_FRACS}
    gens = tt.new_gens()
    st = [p.clone() for p in tt.init]
    t0 = time.time()
    rows = []
    for t in range(tt.T):
        X, Y = tt.data(gens)
        st = tt.step(st, t, [], X, Y, graph=False)
        if t + 1 in rec:
            with torch.enable_grad():
                r_ = snr_probe(tt, st, t + 1, B)
            r_.update(kl=float(tt.kl(st)[0]), lr=LR_STAR[B], seed=a.seed, fingerprint=fp, sec=round(time.time() - t0, 1))
            rows.append(r_)
            print(json.dumps({k: r_[k] for k in ("step", "frac", "kl")} | {
                f"{m}_{s}": round(r_[m][s], 3) for m in ("m1", "m2") for s in ("rho_L", "rho_R")}), flush=True)
    r_final = float(tt.kl(st)[0])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as fh:
        for r_ in rows:
            r_["final"] = r_final
            fh.write(json.dumps(r_) + "\n")



def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--B", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    main()
