"""Cross-check fl.run against results/nonmyopic/nm.py loss_mom_exact (independent implementation of the same recursion).
usage: python check_vs_nm.py"""
import importlib.util
import sys

import numpy as np

sys.argv = ["fl.py", "0", "cand", "--threads", "2"]
spec = importlib.util.spec_from_file_location("fl", "/mnt/home/nghosh/lora/results/finalloss_eval/fl.py")
fl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fl)
spec2 = importlib.util.spec_from_file_location("nm", "/mnt/home/nghosh/lora/results/nonmyopic/nm.py")
nm = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(nm)
rng = np.random.default_rng(0)
M, T = 50, 9000
h = 10 ** rng.uniform(-6, 0, M)
n = 10 ** rng.uniform(-3, 0, M)
z0 = 10 ** rng.uniform(-7, 1, M)
q0 = z0 / h                                      # gain at η0 = 1
eta = 1 - np.arange(T) / T
Z = lambda: np.zeros(M)
st = [Z(), Z(), Z(), np.ones(M), np.ones(M), Z(), Z()]   # I: w̄ = m̄ = 1 (gradient units) -> x0 = 1/h
S, _ = fl.run(z0, 1.0, 0, T, *st, np.ones(M), np.ones((M, 1)), np.ones((M, 1)), np.array([T]), 1e9, 0.9)
L_fl = 0.5 * (n / h) * st[0] + 0.5 * st[3] ** 2 / h
L_nm = nm.loss_mom_exact(q0[None] * eta[:, None], h, n, x0=1.0 / h, m0_steady=True)
rel = np.abs(L_fl - L_nm) / np.abs(L_nm)
print("max rel diff fl vs nm (I model, from 0):", rel.max())
j = 3
w = m = 0.0
for t in range(T):
    z = z0[j] * eta[t]
    A, B = 1 - z * 0.19, -z * 0.81
    w, m = A * w + B * m - 1.0, 0.1 * w + 0.9 * m
print("drift mean, loop vs fl:", w, st[5][j])
print("CHECK_OK" if rel.max() < 1e-9 and abs(w - st[5][j]) < 1e-9 * abs(w) else "CHECK_FAIL")
