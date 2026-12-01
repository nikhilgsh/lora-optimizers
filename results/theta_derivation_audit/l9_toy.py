"""Is L9 consistent with chi>>1 under the whole-network Fisher identity C = H/N?
Exact linear-decay noise loss of a block-diagonal preconditioned quadratic vs Lemma 1 with the marginal chi."""
import sys, numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic"); import nm
rng = np.random.default_rng(0)
nsides, ds = 24, 20; D = nsides*ds; N = 1.0
for shared in (0.0, 3.0, 30.0):
    own = np.zeros((D, D))
    for b in range(nsides):
        A = rng.standard_normal((ds, ds)) * (np.arange(1, ds+1)**-0.5)[None]
        own[b*ds:(b+1)*ds, b*ds:(b+1)*ds] = A @ A.T / ds
    G = rng.standard_normal((D, 8)) * (own.diagonal()**0.5)[:, None]   # shared low-rank cross-side curvature
    H = own + shared * G @ G.T / D
    Y = np.zeros((D, D))   # per-side undamped inverse of own block (block diagonal), as polon
    for b in range(nsides):
        sl = slice(b*ds, (b+1)*ds); w, U = np.linalg.eigh(H[sl, sl]); Y[sl, sl] = U @ np.diag(1/w) @ U.T
    Ys = np.linalg.cholesky(Y); M = Ys.T @ H @ Ys; mu = np.linalg.eigvalsh(M)
    # Lemma 1 per side direction (eigenbasis of own block): kappa_j, y_j = 1/kappa_j, noise n_j = kappa_j/N, chi_j marginal
    rows = []
    for b in range(nsides):
        sl = slice(b*ds, (b+1)*ds); w, U = np.linalg.eigh(H[sl, sl]); E = np.zeros((D, ds)); E[sl] = U
        YHY = Y @ H @ Y / N; Cd = E.T @ YHY @ E; HC = E.T @ H @ YHY @ E
        chi = HC.diagonal() / (w * Cd.diagonal()); rows.append((w, chi))
    kap = np.concatenate([r[0] for r in rows]); chi = np.concatenate([r[1] for r in rows])
    print(f"shared={shared}: median marginal chi {np.median(chi):.2f}  [q10 {np.quantile(chi,.1):.2f}, q90 {np.quantile(chi,.9):.2f}]")
    for S in (1e-3, 0.1, 1.0, 10.0, 100.0):
        c1 = 1.0  # common factor
        exact = 0.5/N*np.sum(mu**2*c1*nm.phi(2*mu*S))
        y = 1/kap
        lem_chi = np.sum(0.5*chi*kap*y**2*(kap/N)*c1*nm.phi(2*y*chi*kap*S))
        lem_1 = np.sum(0.5*kap*y**2*(kap/N)*c1*nm.phi(2*y*kap*S))
        lem_price = np.sum(0.5*chi*kap*y**2*(kap/N)*c1*nm.phi(2*y*kap*S))
        print(f"   S={S:7g} (z_own=2S): exact {exact:.4g} | L1+L9 (chi in price and drain) {lem_chi/exact:.3f}x | chi=1 {lem_1/exact:.3f}x | chi in price only {lem_price/exact:.3f}x")
