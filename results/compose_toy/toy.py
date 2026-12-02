"""Known-answer toy for the composed final-loss model of polon's δ ablation (docs/notes/theta_handoff.md).

Problem (one LoRA linear-regression module per (seed, init) cell; all cells of one δ arm share ONE optimizer, whose
per-pair state makes the cells independent):
  x ~ N(0, Σx), Σx = S^1/2 (I + V κ Vᵀ) S^1/2, S = diag(j^-p_in) (coordinate-diagonal power law, so the diagonal
  q of polon's d-side spans ~4.5 decades and the δ = 1e-4 floor binds), V random d_in x n_corr.
  Weighted loss ½ eᵀ Λ e, Λ = diag(j^-p_out); label noise ε ~ N(0, σ² Λ^-1), so per-sample gradient covariance at the
  optimum is exactly σ² × GN (Fisher identity holds; C = σ² H / b per step).
  Teacher Δ* = s B* A* (rank r, reachable). Population excess loss ½ tr(Λ E Σx Eᵀ), E = s B A − Δ*, exact.
  init "opt": the student starts AT (A*, B*) (pure noise: no signal); init "pert": (A*, B*) + ρ·Gaussian (signal + noise).
Optimizer: polon exactly as results/polon_ablate/run0.out (kl-lowrank-polar-lora, one-sided, merged Fro, Nesterov,
linear decay, lowrank_rank = r), via make_parser + build_optimizer_from_args + build_scheduler; δ per arm.
Model inputs are captured inline at the eval states (precond_sharpness.capture/build/fit_scales/NoiseStats, the
same machinery that produced Y for the real model) and saved for compose_model.py.
# SPLIT: n/a for selection -- the noise statistics use fresh population samples drawn at capture, disjoint from the
#        training batch; H is exact (population), nothing is selected on per-sample data.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn

from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser
from lora_playground import precond_sharpness as ps
from lora_playground.optim import merged_fro_step

HERE = os.path.dirname(os.path.abspath(__file__))
RUN0 = os.path.join(HERE, "..", "polon_ablate", "run0.out")


def run0_args():
    for ln in open(RUN0):
        if ln.startswith('{"_cli_args"'):
            return json.loads(ln)["_cli_args"]
    raise RuntimeError("no _cli_args in run0.out")


def polon_args(lr, T, r, delta, extra=None):
    p = make_parser()
    a = p.parse_args([])
    for k, v in run0_args().items():
        if hasattr(a, k):
            setattr(a, k, v)
    a.device, a.bf16, a.compile = "cpu", False, False
    a.lr, a.max_steps, a.lora_r, a.lora_alpha, a.lowrank_rank = lr, T, r, r, r
    a.lowrank_refresh_every = max(5, round(200 * T / 9000))
    a.precond_delta = delta
    a.log_basic_diagnostics = False
    for k, v in (extra or {}).items():
        setattr(a, k, v)
    return a


class LoRALin(nn.Module):
    def __init__(self, A0, B0):
        super().__init__()
        r, d_in = A0.shape
        d_out = B0.shape[0]
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        with torch.no_grad():
            self.lora_A["default"].weight.copy_(A0)
            self.lora_B["default"].weight.copy_(B0)

    @property
    def A(self):
        return self.lora_A["default"].weight

    @property
    def B(self):
        return self.lora_B["default"].weight


class Toy(nn.Module):
    def __init__(self, inits):
        super().__init__()
        self.mods = nn.ModuleList([LoRALin(A, B) for A, B in inits])


def make_problem(k):
    g = torch.Generator().manual_seed(12345)
    d_in, d_out, r = k.d_in, k.d_out, k.r
    S = torch.arange(1, d_in + 1, dtype=torch.float64) ** (-k.p_in)
    V, _ = torch.linalg.qr(torch.randn(d_in, k.n_corr, generator=g, dtype=torch.float64))
    Sh = S.sqrt()
    Sig = Sh[:, None] * (torch.eye(d_in, dtype=torch.float64) + k.kappa * V @ V.T) * Sh[None, :]
    Lam = torch.arange(1, d_out + 1, dtype=torch.float64) ** (-k.p_out)
    Sig_half = torch.linalg.cholesky(Sig)                      # x = Sig_half z
    # teacher, balanced: A* (r x d_in), B* (d_out x r), s = 1
    Ad = torch.randn(r, d_in, generator=g, dtype=torch.float64)
    Bd = torch.randn(d_out, r, generator=g, dtype=torch.float64)
    Ud, sd, Vd = torch.linalg.svd(Bd @ Ad, full_matrices=False)
    Ds = Ud[:, :r] @ torch.diag(sd[:r]) @ Vd[:r]
    Ds = Ds / math.sqrt(0.5 * float(torch.trace(Lam[:, None] * Ds @ Sig @ Ds.T)))   # ½ tr(Λ Δ Σ Δᵀ) = 1
    U2, s2, V2 = torch.linalg.svd(Ds, full_matrices=False)
    Bs = U2[:, :r] * s2[:r].sqrt()
    As = s2[:r].sqrt()[:, None] * V2[:r]
    return dict(Sig=Sig, Sig_half=Sig_half, Lam=Lam, Dstar=Ds, Astar=As, Bstar=Bs, S=S)


def excess(A, B, pb):
    E = A.new_tensor(0) + (B.double() @ A.double()) - pb["Dstar"]
    return 0.5 * float(torch.trace(pb["Lam"][:, None] * E @ pb["Sig"] @ E.T))


def per_sample_grads(A, B, pb, x, eps):
    """g_A,i = Bᵀ Λ e_i x_iᵀ, g_B,i = Λ e_i x_iᵀ Aᵀ, e = (BA − Δ*) x − ε (s = 1). x: n x d_in, eps: n x d_out."""
    A, B = A.double(), B.double()
    e = x @ (B @ A - pb["Dstar"]).T - eps                         # n x d_out
    le = e * pb["Lam"][None, :]
    gA = torch.einsum("na,ni->nai", le @ B, x)                    # n x r x d_in
    gB = torch.einsum("no,na->noa", le, x @ A.T)                  # n x d_out x r
    return gA, gB


def draw(pb, n, gen, sigma):
    z = torch.randn(n, pb["Sig"].shape[0], generator=gen, dtype=torch.float64)
    x = z @ pb["Sig_half"].T
    eps = sigma * torch.randn(n, pb["Lam"].shape[0], generator=gen, dtype=torch.float64) / pb["Lam"].sqrt()[None, :]
    return x, eps


@torch.no_grad()
def capture_model_inputs(opt, model, pb, k, lr_now, gen_noise, cf_delta=None):
    """Everything compose_model.py needs at this state, BEFORE opt.step() (grads set). Returns (record, fm, cap) and
    fm.scales must be fitted after the step (fit_scales). cf_delta: counterfactual D^-1/2 = rdinv(q, cf_delta) with
    the same rank-k X (the real model's polon_d8), s from the merged-Fro rule at lr_now."""
    old = opt.rdinv_delta
    if cf_delta is not None:
        opt.rdinv_delta = cf_delta
    try:
        cap = ps.capture(opt)
    finally:
        opt.rdinv_delta = old
    fm = ps.build(opt, cap)
    return cap, fm


@torch.no_grad()
def kmats(fm, n_pairs, d_in, d_out):
    """Explicit K matrices: A side K E = E Ka (Ka d_in x d_in), B side K E = Kb E (Kb d_out x d_out)."""
    out = []
    for i in range(n_pairs):
        Ka = fm.k_in[2 * i](torch.eye(d_in))            # rows of I treated as r rows: (I) Ka
        Kb = fm.k_in[2 * i + 1](torch.eye(d_out))
        # adjoint check against k_out
        Kat = fm.k_out[2 * i](torch.eye(d_in)); Kbt = fm.k_out[2 * i + 1](torch.eye(d_out))
        out.append((Ka.double(), Kb.double(), float((Kat - Ka.T).abs().max() / Ka.abs().max()),
                    float((Kbt - Kb.T).abs().max() / Kb.abs().max())))
    return out


@torch.no_grad()
def noise_parts(fm, model, pb, k, n_noise, gen, scales, nu, b_seq):
    """NoiseStats over n_noise fresh population samples (per-sample grads), then the mean map parts."""
    nst = ps.NoiseStats(fm)
    mods = model.mods
    G = [per_sample_grads(m.A, m.B, pb, *draw(pb, n_noise, gen, k.sigma)) for m in mods]
    for j in range(n_noise):
        grads = []
        for gA, gB in G:
            grads += [gA[j].float(), gB[j].float()]
        nst.add(grads)
    parts, info = nst.mean_map(scales, b_seq=b_seq, nu=nu)
    return parts, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=9000)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--inits", default="opt,pert")
    ap.add_argument("--rho", type=float, default=0.3, help="init perturbation scale (relative to factor rms)")
    ap.add_argument("--deltas", default="1e-4,1e-8")
    ap.add_argument("--d_in", type=int, default=512)
    ap.add_argument("--d_out", type=int, default=128)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--p_in", type=float, default=1.66)
    ap.add_argument("--p_out", type=float, default=0.95)
    ap.add_argument("--n_corr", type=int, default=8)
    ap.add_argument("--kappa", type=float, default=2.0)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--cap_fracs", default="0.5", help="model-input capture states as fractions of T ('' = none)")
    ap.add_argument("--n_noise", type=int, default=4096)
    ap.add_argument("--extra", default="{}", help="JSON dict of arg overrides (bisection swaps)")
    ap.add_argument("--tag", default="")
    k = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    pb = make_problem(k)
    seeds = [int(s) for s in k.seeds.split(",")]
    inits = k.inits.split(",")
    cells = [(s, ini) for s in seeds for ini in inits]
    deltas = [float(x) for x in k.deltas.split(",")]
    caps = [int(round(float(f) * k.T)) for f in k.cap_fracs.split(",") if f]
    extra = json.loads(k.extra)

    def init_of(seed, ini):
        A, B = pb["Astar"].clone(), pb["Bstar"].clone()
        if ini.startswith("pert"):
            rho = float(ini[4:]) if len(ini) > 4 else k.rho
            g = torch.Generator().manual_seed(777 + seed)
            A = A + rho * A.pow(2).mean().sqrt() * torch.randn(A.shape, generator=g, dtype=torch.float64)
            B = B + rho * B.pow(2).mean().sqrt() * torch.randn(B.shape, generator=g, dtype=torch.float64)
        return A.float(), B.float()

    arms = []
    for d in deltas:
        model = Toy([init_of(*c) for c in cells])
        args = polon_args(k.lr, k.T, k.r, d, extra)
        opt, _ = build_optimizer_from_args(args, model, args.optimizer, None, None)
        sched = build_scheduler(args, opt)
        arms.append(dict(delta=d, model=model, opt=opt, sched=sched, args=args))
    nu = ps.momentum_noise_factor(float(arms[0]["opt"].beta1), bool(arms[0]["opt"].cw_nesterov))
    meta = dict(k=vars(k), cells=cells, nu=nu, opt_type=type(arms[0]["opt"]).__name__,
                opt_delta=[a["opt"].delta for a in arms], lowrank_refresh_every=arms[0]["args"].lowrank_refresh_every)
    print(json.dumps(meta), flush=True)
    loss_rec = {i: [] for i in range(len(arms))}
    step_norm = np.zeros((len(arms), k.T, len(cells)))
    lr_hist = np.zeros(k.T)
    capd = []
    gen_data = torch.Generator().manual_seed(2024)
    t0 = time.time()
    for t in range(k.T):
        data = [draw(pb, k.b, gen_data, k.sigma) for _ in cells]
        lr_hist[t] = arms[0]["opt"].param_groups[0]["lr"]
        for ai, arm in enumerate(arms):
            model, opt = arm["model"], arm["opt"]
            loss = 0.0
            for m, (x, eps) in zip(model.mods, data):
                e = x.float() @ (m.B @ m.A).T - (x @ pb["Dstar"].T + eps).float()
                loss = loss + 0.5 * (e.pow(2) * pb["Lam"].float()[None, :]).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            pre = [(m.A.detach().clone(), m.B.detach().clone()) for m in model.mods]
            rec = None
            if t in caps:
                rec = dict(arm=ai, delta=arm["delta"], step=t, lr_now=lr_hist[t], cells=[])
                cap, fm = capture_model_inputs(opt, model, pb, k, lr_hist[t], None)
                cf = None
                if ai == 0 and len(deltas) > 1:
                    cf = capture_model_inputs(opt, model, pb, k, lr_hist[t], None, cf_delta=deltas[1])
            opt.step()
            arm["sched"].step()
            with torch.no_grad():
                for ci, (m, (A0, B0)) in enumerate(zip(model.mods, pre)):
                    step_norm[ai, t, ci] = float((m.B @ m.A - B0 @ A0).norm())
            if rec is not None:
                deltas_t = []
                for m, (A0, B0) in zip(model.mods, pre):
                    deltas_t += [(m.A.detach() - A0).float(), (m.B.detach() - B0).float()]
                ps.fit_scales(fm, deltas_t)
                gN = torch.Generator().manual_seed(99_000 + t)
                parts, info = noise_parts(fm, model, pb, k, k.n_noise, gN, fm.scales, nu, float(k.b))
                Ks = kmats(fm, len(cells), k.d_in, k.d_out)
                rec.update(scales=fm.scales, fit_resid=fm.fit_resid, info={kk: v for kk, v in info.items()},
                           A=[A0.double() for A0, _ in pre], B=[B0.double() for _, B0 in pre],
                           K=[(a, b) for a, b, _, _ in Ks], adj_err=[(c, d) for _, _, c, d in Ks],
                           parts=[tuple(x.double() if torch.is_tensor(x) else x for x in p) for p in parts],
                           q=[x.double() for x in fm.q])
                if cf is not None:
                    capc, fmc = cf
                    sc = []
                    for i, (A0, B0) in enumerate(pre):
                        WA, WB = fmc.direction(2 * i), fmc.direction(2 * i + 1)
                        dA, dB, s, _ = merged_fro_step(A0[None], B0[None], WA[None], WB[None], float(lr_hist[t]),
                                                       scale=1.0)
                        sc += [float(s) / float(WA.norm()), float(s) / float(WB.norm())]
                    gN = torch.Generator().manual_seed(99_000 + t)          # same noise samples as polon's
                    partsc, infoc = noise_parts(fmc, model, pb, k, k.n_noise, gN, sc, nu, float(k.b))
                    Kc = kmats(fmc, len(cells), k.d_in, k.d_out)
                    rec["cf"] = dict(delta=deltas[1], scales=sc, K=[(a, b) for a, b, _, _ in Kc],
                                     parts=[tuple(x.double() if torch.is_tensor(x) else x for x in p) for p in partsc])
                capd.append(rec)
                print(f"[cap] arm {ai} step {t}: fit_resid max {max(fm.fit_resid):.2e}, adj_err max "
                      f"{max(max(a) for a in rec['adj_err']):.1e} ({time.time() - t0:.0f}s)", flush=True)
        if (t + 1) % k.eval_every == 0 or t == 0:
            for ai, arm in enumerate(arms):
                loss_rec[ai].append((t + 1, [excess(m.A.detach(), m.B.detach(), pb) for m in arm["model"].mods]))
        if (t + 1) % max(1, k.T // 10) == 0:
            msg = " | ".join(f"δ={arm['delta']:g}: " + " ".join(f"{v:.3e}" for v in loss_rec[ai][-1][1])
                             for ai, arm in enumerate(arms))
            print(f"step {t + 1} ({time.time() - t0:.0f}s) {msg}", flush=True)
    init_loss = [excess(*[x.double() for x in init_of(*c)], pb) for c in cells]
    torch.save(dict(meta=meta, loss=loss_rec, step_norm=step_norm, lr=lr_hist, caps=capd, init_loss=init_loss,
                    problem={kk: v for kk, v in pb.items()}), k.out)
    print("TOY_OK", k.out, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
