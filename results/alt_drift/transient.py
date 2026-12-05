"""Both rules from the code's start ("first", prior N0 = I) on i.i.d. Gaussian blocks with second moment T:
per-step change of the applied metric's action on a fixed momentum, u = M Yhat / ||M Yhat||_F (analyze.py's dYv), and
the scale-free log-diagonal increments (dlogD rms, lag-1 autocorrelation), in a transient window and a late window.
usage: python transient.py <kind> <d> <k> <reps> [late]"""
import json, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/alt_drift")    # bootstrap: sibling scratch module, not a package
from toy import track, clip, reexpress, ndiag, orth, make_T, DELTA

import os
beta = 0.99
HEAVY = os.environ.get("HEAVY", "0") == "1"
ROT = float(os.environ.get("ROT", "0"))     # rms rotation angle per step per direction
rho = 1 - beta


def first_state(Zt, k):
    r, d = Zt.shape
    ev, W = np.linalg.eigh(Zt @ Zt.T)
    ev, W = ev[::-1][:k], W[:, ::-1][:, :k]
    U = orth(Zt.T @ (W / np.sqrt(np.maximum(ev, 1e-30))))
    K = beta + rho * ((Zt @ U) ** 2).sum(0)
    l = (beta * d + rho * (Zt ** 2).sum() - K.sum()) / (d - k)
    return (U,) + clip(K, l, d)


def Yhat(wh, U, K, l, T):
    d = wh.size
    R = (np.eye(d) - U @ U.T) / l + (U / K[None, :]) @ U.T
    Y = wh[:, None] * R * wh[None, :]
    return Y * d / np.trace(Y @ T)


def run(T, k, steps, rng, M, windows, drift=(0.0, 1.0)):
    d = T.shape[0]
    Lz = np.linalg.cholesky(T + 1e-14 * np.trace(T) / d * np.eye(d))
    r = k
    rec = {"cand": {}, "phi": {}}
    q = np.zeros(d); st_c = None
    phase = np.random.default_rng(7).uniform(0, 2 * np.pi, d)
    Rt = np.eye(d)
    if ROT > 0:
        from scipy.linalg import expm
        A = np.random.default_rng(8).standard_normal((d, d)); A = A - A.T
        Rstep = expm(ROT * A / np.linalg.norm(A) * np.sqrt(d))
    st_p = None
    need = set(t for a, b in windows for t in range(a, b + 1))
    for t in range(1, steps + 1):
        Z = rng.standard_normal((r, d)) @ Lz.T / np.sqrt(r)
        if HEAVY:               # rows multivariate t (df 3): heavy-tailed block statistics
            Z = Z * np.sqrt(3.0 / rng.chisquare(3.0, size=(r, 1)))
        if ROT > 0:             # eigenvector drift T_t = R_t T R_t^T, R_t = expm(t ROT Omega), Omega unit-Frobenius skew
            Z = Z @ Rt.T
            Rt = Rstep @ Rt
        if drift[0] > 0:        # raw per-coordinate scale drift T_t = S_t T S_t, log s_j = A sin(2 pi t / P + phi_j)
            Z = Z * np.exp(drift[0] * np.sin(2 * np.pi * t / drift[1] + phase))[None, :]
        S = Z.T @ Z
        bd = np.diag(S)
        # ---- phi
        if st_p is None:
            D0 = bd + DELTA * bd.max()
            m = beta * D0 + rho * bd
            wh = D0 ** -0.5
            U, K, l = first_state(Z * wh[None, :], k)
        else:
            D, m, U, K, l = st_p
            wh = D ** -0.5
            U, K, l = track(U, K, l, wh[:, None] * S * wh[None, :], beta)
            m = beta * m + rho * bd
        Dn = m / ndiag(U, K, l)
        Dn = np.maximum(Dn, DELTA * Dn.max())
        st_p = (Dn, m, U, K, l)
        # ---- cand (q before this block's update, debiased; the tracker starts at step 2)
        if t >= 2:
            s0 = 1 - beta ** (t - 1)
            Dq = q / s0 + DELTA * q.max() / s0
            wh = Dq ** -0.5
            if st_c is None:
                U, K, l = first_state(Z * wh[None, :], k)
            else:
                Wo, U, K, l = st_c
                U, K, l = reexpress(U, K, l, wh / Wo)
                U, K, l = track(U, K, l, wh[:, None] * S * wh[None, :], beta)
            st_c = (wh, U, K, l)
        q = beta * q + rho * bd
        if t in need and st_c is not None:
            Dp, _, Up, Kp, lp = st_p
            rec["phi"][t] = (Dp ** -0.5, Up, Kp, lp)
            rec["cand"][t] = st_c
    out = {}
    for rule in ("cand", "phi"):
        for (a, b) in windows:
            du, x = [], []
            for s in range(a, b + 1):
                wh, U, K, l = rec[rule][s]
                lD = -2 * np.log(wh)
                x.append(lD - lD.mean())
            for s in range(a, b):
                u0 = M @ Yhat(*rec[rule][s], T); u1 = M @ Yhat(*rec[rule][s + 1], T)
                du.append(np.linalg.norm(u1 / np.linalg.norm(u1) - u0 / np.linalg.norm(u0)))
            x = np.array(x); inc = np.diff(x, axis=0)
            out[(rule, a)] = (np.mean(du), np.sqrt((inc ** 2).mean(1)).mean(), (inc[1:] * inc[:-1]).sum(),
                              np.sqrt((inc[1:] ** 2).sum() * (inc[:-1] ** 2).sum()))
    return out


def main():
    kind, d, k, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    late = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
    drift = (float(sys.argv[6]), float(sys.argv[7])) if len(sys.argv) > 7 else (0.0, 1.0)
    T = make_T(kind, d, k)
    windows = [(100, 150), (late, late + 50)]
    acc = {}
    for rep in range(reps):
        rng = np.random.default_rng(100 + rep)
        M = (np.linalg.cholesky(T + 1e-12 * np.eye(d)) @ rng.standard_normal((d, 8))).T
        o = run(T, k, late + 50, rng, M, windows, drift)
        for key, v in o.items():
            acc.setdefault(key, []).append(v)
    res = {"kind": kind, "d": d, "k": k, "reps": reps, "drift_A_P": drift, "heavy": HEAVY, "rot": ROT}
    for (rule, a), vs in acc.items():
        vs = np.array(vs)
        res[f"{rule}@{a}"] = {"dYv": vs[:, 0].mean(), "dYv_se": vs[:, 0].std() / np.sqrt(len(vs)),
                             "dlogD_rms": vs[:, 1].mean(), "dlogD_ac1": vs[:, 2].sum() / vs[:, 3].sum()}
    for a, _ in windows:
        res[f"ratio_phi_over_cand@{a}"] = {q: res[f"phi@{a}"][q] / res[f"cand@{a}"][q] for q in ("dYv", "dlogD_rms")}
    json.dump(res, open(f"/mnt/home/nghosh/lora/results/alt_drift/transient_{kind}{d}_k{k}" + (f"_drift{drift[0]}_{int(drift[1])}" if drift[0] > 0 else "") + ("_heavy" if HEAVY else "") + (f"_rot{ROT}" if ROT > 0 else "") + ".json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
