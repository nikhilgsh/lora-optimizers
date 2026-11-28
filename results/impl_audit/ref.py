"""float64 transcription of docs/notes/dside_metric_coherent.md Section 6 (rule (6), D_q, Table 3) against the code.
Written from the note's equations; where the note leaves a choice open the choice is a named argument."""
import sys
sys.path.insert(0, "/tmp/claude-2635/-mnt-home-nghosh-lora/ca266854-fe26-47f2-98fb-5225209d7045/scratchpad/af885_audit")
import torch
from h import CAND_RUN, build, grads, swap

f64 = torch.float64


def qr_pos(X):
    Q, Rm = torch.linalg.qr(X)
    s = torch.sign(torch.diagonal(Rm)); s[s == 0] = 1
    return Q * s


def N_of(U, K, l):
    d = U.shape[0]
    return l * (torch.eye(d, dtype=f64) - U @ U.T) + (U * K) @ U.T


def constrained(c, a, d, k):
    """min over K_i >= l of sum_i (c_i / K_i + log K_i) + a / l + (d - k) log l  (Theorem 2(a)'s objective with the
    family's constraint), by enumeration of the pooled set (the m smallest c)."""
    cs, order = torch.sort(c)
    best = None
    for m in range(k + 1):
        l = (a + cs[:m].sum()) / (d - k + m)
        Kc = cs.clone(); Kc[:m] = l
        if m < k and bool((cs[m:] < l).any()):
            continue
        obj = (cs / Kc + Kc.log()).sum() + a / l + (d - k) * l.log()
        if best is None or obj < best[0]:
            best = (obj, Kc, l)
    K = torch.empty_like(c); K[order] = best[1]
    return K, best[2]


class Side:
    """One side: the note's state (D, U, K, l) and running diagonal q."""

    def __init__(self, d, k, cb, delta, stride, q0, floor, rebase, scalar):
        self.d, self.k, self.cb, self.delta, self.stride = d, k, cb, delta, stride
        self.beta = cb ** stride
        self.q = torch.full((d,), q0, dtype=f64)
        self.U = None; self.K = None; self.l = None; self.Dprev = None
        self.floor, self.rebase, self.scalar = floor, rebase, scalar

    def Dq(self):
        return self.q / self.q.max() + self.delta                      # D_q := q / q_max + delta

    def applied(self):
        """(D_q, U, K / l) the step applies at this moment (Table 3: the current D_q, K_i / l at unit level)."""
        return self.Dq(), self.U, None if self.U is None else self.K / self.l

    def block(self, Z, t):
        d, k, beta = self.d, self.k, self.beta
        rho = 1 - beta
        if t % self.stride == 0 and t >= 2:                             # tracked block (t = 1: no diagonal before it)
            c = {"qmax_over_s0": self.q.max() / (1 - self.cb ** (t - 1)), "none": 1.0}[self.scalar]
            D = self.Dq() * c                                           # D_q times a scalar, read before block s
            Zt = Z / D.sqrt()
            if self.U is None:                                          # first block: prior N0 = I at weight beta
                C = beta * torch.eye(d, dtype=f64) + rho * Zt.T @ Zt
                ev, V = torch.linalg.eigh(C)
                U = V[:, -k:].flip(-1)
                K = beta + rho * (Zt @ U).square().sum(0)
                l = (beta * d + rho * Zt.square().sum() - K.sum()) / (d - k)
            else:
                U0, K0, l0 = self.U, self.K, self.l
                if self.rebase:                                         # the model in the new diagonal's coordinates
                    s = (self.Dprev / D).sqrt()
                    SNS = s[:, None] * N_of(U0, K0, l0) * s[None, :]
                    U0 = qr_pos(s[:, None] * U0)
                    K0 = torch.einsum("di,de,ei->i", U0, SNS, U0)
                    l0 = (torch.trace(SNS) - K0.sum()) / (d - k)
                V = Zt @ U0
                K = beta * K0 + rho * V.square().sum(0)                                         # (6)
                l = beta * l0 + rho * (Zt.square().sum() - V.square().sum()) / (d - k)          # (6)
                U = qr_pos(U0 * K0 + (rho / beta) * Zt.T @ V)                                    # (6)
            if self.floor:
                K, l = constrained(K, (d - k) * l, d, k)
            self.U, self.K, self.l, self.Dprev = U, K, l, D
        self.q = self.cb * self.q + (1 - self.cb) * Z.square().sum(0)   # running average of the squared entries


def compare(flags, steps=14, scalar="qmax_over_s0", verbose=True):
    args, m, opt = build(flags)
    cb, delta, stride = opt.curvature_beta, opt.delta, opt.lowrank_sketch_stride
    r = opt.pairs[0][0].shape[0]
    refs = {}
    for i, (A, B) in enumerate(opt.pairs):
        for side, d in (("A", A.shape[1]), ("B", B.shape[0])):
            k = opt._lr_store[((A.shape[1], B.shape[0]), side)]["oiK"].shape[-1]
            refs[(i, side)] = Side(d, k, cb, delta, stride, 1e-12, opt._oi_floor, opt._oi_rebase, scalar)
    worst = {"N": 0.0, "Y": 0.0, "D": 0.0, "orth": 0.0, "KminL": float("inf")}
    for t in range(1, steps + 1):
        grads(m, t)
        # what the step is about to apply (state before block t) against the reference
        for i, (A, B) in enumerate(opt.pairs):
            for side in ("A", "B"):
                Dc, Uc, Kc = opt.applied_dside_factors(i, side)
                Dr, Ur, Kr = refs[(i, side)].applied()
                Dc, Uc, Kc = Dc.double(), Uc.double(), Kc.double()
                worst["D"] = max(worst["D"], ((Dc - Dr).abs() / Dr).max().item())
                d = Dr.shape[0]
                Rc = torch.eye(d, dtype=f64) + (Uc * (1 / Kc - 1)) @ Uc.T          # the step's R / w at unit level
                Rr = torch.eye(d, dtype=f64) if Ur is None else torch.eye(d, dtype=f64) + (Ur * (1 / Kr - 1)) @ Ur.T
                worst["Y"] = max(worst["Y"], (torch.linalg.norm(Rc - Rr) / torch.linalg.norm(Rr)).item())
        Z = {}
        for i, (A, B) in enumerate(opt.pairs):
            Z[(i, "A")] = A.grad.double() / r ** 0.5
            Z[(i, "B")] = B.grad.double().T / r ** 0.5
        opt.step()
        for key, ref in refs.items():
            ref.block(Z[key], t)
        for idxs, gkey in opt._lr_groups.items():
            for side in ("A", "B"):
                st = opt._lr_store[(gkey, side)]
                for j, i in enumerate(idxs):
                    ref = refs[(i, side)]
                    if ref.U is None:
                        assert float(st["oion"][j]) == 0.0, (t, i, side)
                        continue
                    assert float(st["oion"][j]) == 1.0, (t, i, side)
                    U, K, l = st["oiU"][j].double(), st["oiK"][j].double(), st["oil"][j].double()
                    Nc, Nr = N_of(U, K, l), N_of(ref.U, ref.K, ref.l)
                    e = (torch.linalg.norm(Nc - Nr) / torch.linalg.norm(Nr)).item()
                    worst["N"] = max(worst["N"], e)
                    worst["orth"] = max(worst["orth"], (U.T @ U - torch.eye(U.shape[1], dtype=f64)).abs().max().item())
                    worst["KminL"] = min(worst["KminL"], (K.min() / l).item())
                    if verbose and e > 1e-3:
                        print(f"  t={t} pair={i} side={side} relerr N {e:.3e} l code {l.item():.5f} ref {ref.l.item():.5f}")
    return worst


if __name__ == "__main__":
    clean = swap(swap(CAND_RUN, "precond_delta", "1e-8"), "lowrank_sketch_stride", 1)
    cases = {
        "clean (first+floor+rebase, d1e-8, stride1)": clean,
        "as run (d1e-4, stride2)": CAND_RUN,
        "no floor": swap(clean, "lowrank_track_floor", None),
        "no rebase": swap(clean, "lowrank_track_rebase", None),
        "no floor no rebase": swap(swap(clean, "lowrank_track_floor", None), "lowrank_track_rebase", None),
    }
    for name, fl in cases.items():
        print(name, compare(fl), flush=True)
    print("clean, reference whitened by D_q alone (no scalar):", compare(clean, scalar="none", verbose=False))
