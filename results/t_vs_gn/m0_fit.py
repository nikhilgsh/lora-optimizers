"""M0 of polar_step_flow.md §5h: the eval-loss gap between two runs as g(t) = a + b·η(t), η the lr as a fraction of its
peak (B16 linear: η = 1 − t/9000; B128 wsd50: 1 until step 562.5, then linear to 0 at 1125). Least squares over the
listed evals of each pair (one seed each); reports a, b (×1e-3) and the largest absolute residual.
usage: python results/t_vs_gn/m0_fit.py"""
import glob, json
import numpy as np
R = "/mnt/home/nghosh/lora/"
def ev(f):
    out = {}
    for line in open(f):
        if '"event": "eval"' in line:
            try:
                e = json.loads(line); out[e["step"]] = e["eval_loss"]
            except Exception:
                pass
    return out
def best(files):
    runs = [r for r in ((f, ev(f)) for f in files) if r[1]]
    return min(runs, key=lambda r: r[1][max(r[1])])[1]
lp = lambda n: ev(R + f"results/long_pair/{n}.out")
lin = lambda s: 1 - s / 9000
wsd = lambda s: min(1.0, (1125 - s) / 562.5)
B16 = list(range(4000, 9001, 500))
pairs = [
    ("B128 wsd50: polon − cand", best(glob.glob(R + "logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/run_info/logs/log_*.out")),
     best(glob.glob(R + "results/cand_b128/cand_b128_lr*.out")), wsd, [500, 625, 750, 875, 1000, 1125]),
    ("B16: ℓ=1 − cand, lr 0.12", lp("lin_cand_l1_lr0.12"), lp("lin_cand_lr0.12"), lin, B16),
    ("B16: Φ − cand, lr 0.12", lp("lin_phi_lr0.12"), lp("lin_cand_lr0.12"), lin, B16),
    ("B16: Φ − cand, lr 0.08", lp("lin_phi_lr0.08"), lp("lin_cand_lr0.08"), lin, B16),
    ("B16: Φ − cand, lr 0.19", lp("lin_phi_lr0.19"), lp("lin_cand_lr0.19"), lin, B16),
    ("B16: cand lr 0.19 − 0.12", lp("lin_cand_lr0.19"), lp("lin_cand_lr0.12"), lin, B16),
    ("B16: cand lr 0.08 − 0.12", lp("lin_cand_lr0.08"), lp("lin_cand_lr0.12"), lin, B16),
    ("B16: Φ lr 0.19 − 0.12", lp("lin_phi_lr0.19"), lp("lin_phi_lr0.12"), lin, B16),
]
for name, A, B, eta, steps in pairs:
    y = np.array([(A[s] - B[s]) * 1e3 for s in steps]); X = np.array([[1, eta(s)] for s in steps])
    (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    print(f"{name:28s} a {a:+.2f}  b {b:+.2f}  max|res| {abs(X @ [a, b] - y).max():.2f}  (n={len(steps)})")
print("M0_FIT_OK")
