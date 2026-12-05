"""Task-1 checks on one draw and on average.

(1) The integrand identity: dF[M] = (2/pi) int (s^2 Q M Qt - Q N M^T N Qt) ds, evaluated in closed form
    through the thin SVD N = U diag(sig) V^T:
      term A = U [ K o (U^T M V) ] V^T + U diag(1/sig) U^T M (I - V V^T),   K_ij = 1/(sig_i + sig_j)
      term B = U [ K o (U^T M V)^T ] V^T
    compared with a central finite difference of F = polar rows.
(2) The size of E[term B] relative to E[dF] (Stein: O(1/d) relative).

Run: python results/msign_de/check_terms.py
"""
import numpy as np

from de import make_case, polar_rows, sqrtm_psd


def terms(N, M):
    U, sig, Vt = np.linalg.svd(N, full_matrices=False)
    V = Vt.T
    K = 1 / (sig[:, None] + sig[None, :])
    Mp = U.T @ M @ V
    A = U @ (K * Mp) @ Vt + U @ np.diag(1 / sig) @ U.T @ M @ (np.eye(N.shape[1]) - V @ Vt)
    B = U @ (K * Mp.T) @ Vt
    return A, B


def main():
    rng = np.random.default_rng(7)
    for (r, d) in [(32, 48), (32, 96), (32, 320), (8, 96), (64, 96)]:
        C, T, Uc, Ut, c, psi = make_case(r, d, 10, 10, rng)
        Ch, Th = sqrtm_psd(C), sqrtm_psd(T)
        M = rng.standard_normal((r, d))
        N = Ch @ rng.standard_normal((r, d)) @ Th
        A, B = terms(N, M)
        eps = 1e-6
        fd = (polar_rows(N + eps * M) - polar_rows(N - eps * M)) / (2 * eps)
        idt = np.linalg.norm(A - B - fd) / np.linalg.norm(fd)
        sA = np.zeros((r, d)); sB = np.zeros((r, d))
        n = 4000
        for _ in range(n):
            N = Ch @ rng.standard_normal((r, d)) @ Th
            A, B = terms(N, M)
            sA += A; sB += B
        EA, EB = sA / n, sB / n
        print(f"r={r:3d} d={d:4d}  identity rel err={idt:.1e}  "
              f"|E termB|/|E dF|={np.linalg.norm(EB)/np.linalg.norm(EA-EB):.4f}  1/r={1/r:.4f}  1/d={1/d:.4f}")


if __name__ == "__main__":
    main()
