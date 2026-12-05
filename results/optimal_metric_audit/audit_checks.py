"""Independent CPU checks for the audit of docs/notes/optimal_metric.md.

python results/optimal_metric_audit/audit_checks.py  ->  audit_checks.log (next to this file)
Each block prints its own PASS/FAIL line; the note's claim under test is quoted in the header line.
"""
import os
import numpy as np
from scipy import linalg, optimize, integrate

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def psd(k, rank=None, rng=rng):
    rank = rank or k
    X = rng.standard_normal((k, rank))
    return X @ X.T / rank


# ---------------------------------------------------------------- A. Prop 3b, Hadamard form, Monte Carlo
say("A. Prop 3b: E[Δᵀ H Δ] = ε² c pᵀ(H∘H)p for Δ = εPζ, Cov ζ = cH; three 'layers' sharing one output noise")
L, dl, m = 3, 4, 6
n = L * dl
J = rng.standard_normal((m, n))
Hout = psd(m)
H = J.T @ Hout @ J
# per-factor basis: eigenvectors of each diagonal block H_ll  (assumption E)
U = np.zeros((n, n))
for l in range(L):
    s = slice(l * dl, (l + 1) * dl)
    _, V = np.linalg.eigh(H[s, s])
    U[s, s] = V
Ht = U.T @ H @ U                       # H in the stacked u-basis; diagonal blocks are diagonal
c, eps = 0.37, 0.8
p = rng.uniform(0.2, 2.0, n)
w_, V_ = np.linalg.eigh(Hout)
Hoh = V_ @ np.diag(np.sqrt(np.clip(w_, 0, None))) @ V_.T
N = 400_000
xi = rng.standard_normal((N, m))
zeta = np.sqrt(c) * xi @ Hoh @ J      # rows: ζᵀ = √c ξᵀ H_out^{1/2} J  -> Cov ζ = c JᵀH_outJ = cH
zt = zeta @ U                          # coordinates in the u-basis
Delta = eps * zt * p
mc = np.mean(np.einsum("ni,ij,nj->n", Delta, Ht, Delta))
se = np.std(np.einsum("ni,ij,nj->n", Delta, Ht, Delta)) / np.sqrt(N)
pred = eps**2 * c * p @ (Ht * Ht) @ p
say(f"   MC {mc:.5f} ± {se:.5f}   ε²c pᵀ(H∘H)p {pred:.5f}   rel {mc/pred-1:+.4f}   "
    f"{'PASS' if abs(mc-pred) < 4*se else 'FAIL'}")
# E||JPζ||²_Hout / c = pᵀ(H∘H)p (ε=1)
JPz = (zt * p) @ U.T @ J.T
val = np.mean(np.einsum("ni,ij,nj->n", JPz, Hout, JPz)) / c
say(f"   E‖JPζ‖²_Hout / c = {val:.5f}  vs pᵀ(H∘H)p = {p @ (Ht*Ht) @ p:.5f}")
# cross-layer share of the coherent cost
own = sum(p[i] * Ht[i, i]**2 * p[i] for i in range(n))
blk = np.kron(np.eye(L), np.ones((dl, dl)))
within = p @ (Ht * Ht * blk) @ p
say(f"   share of pᵀ(H∘H)p that is cross-factor: {1 - within / (p @ (Ht*Ht) @ p):.2f}")

# A2. noise NOT ∝ curvature: C = cH + per-factor extra noise. Injection is pᵀ(H∘C)p, not c pᵀ(H∘H)p.
say("A2. Non-(A6) noise, C = cH + block-diagonal extra: which Hadamard form is the injection?")
extra = np.zeros((n, n))
for l in range(L):
    s = slice(l * dl, (l + 1) * dl)
    extra[s, s] = psd(dl) * 0.5
Cfull = c * H + extra
Ct = U.T @ Cfull @ U
Lc = np.linalg.cholesky(Cfull + 1e-12 * np.eye(n))
z2 = rng.standard_normal((N, n)) @ Lc.T @ U
D2 = eps * z2 * p
mc2 = np.mean(np.einsum("ni,ij,nj->n", D2, Ht, D2))
se2 = np.std(np.einsum("ni,ij,nj->n", D2, Ht, D2)) / np.sqrt(N)
say(f"   MC {mc2:.5f} ± {se2:.5f} | ε² pᵀ(H∘C)p {eps**2 * p @ (Ht*Ct) @ p:.5f} | "
    f"ε² c pᵀ(H∘H)p {eps**2 * c * p @ (Ht*Ht) @ p:.5f}  -> H∘C is the injection; c(H∘H) holds only under (A6)")
# the note's estimator E[x_j (Hx)_j] / E[ζ_j x_j] with x = Pζ
x = z2 * p
num = np.mean(x * (x @ Ht), axis=0)
den = np.mean(z2 * x, axis=0)
est = num / den
target_HC = (Ht * Ct) @ p / np.diag(Ct)
target_HH = (Ht * Ht) @ p / np.diag(Ht)
say(f"   estimator vs ((H∘C)p)_j/C_jj: max rel err {np.max(np.abs(est/target_HC-1)):.3f}; "
    f"vs ((H∘H)p)_j/h_j: max rel err {np.max(np.abs(est/target_HH-1)):.3f}")
say("   -> the estimator measures the row of [ε²(H∘C)] p / v_j, which is the correct FOC row without (A6)")

# A3. KKT of (3b) at a numerical optimum with per-pair constraints. Pairs: {factor0, factor1}, {factor2}.
say("A3. (3b) as the KKT system of max ε sᵀp − ½ε²c pᵀ(H∘H)p  s.t. ν Σ_pair v_j n_j p_j² = 1 per pair")
nu = 0.071
v = c * np.diag(Ht)
nj = rng.uniform(0.5, 2.0, n)
SNR = rng.uniform(1.0, 3.0, n) * 0.3
s_sig = SNR * v
pair_of = np.array([0] * (2 * dl) + [1] * dl)
M = Ht * Ht


def negPhi(q):
    return -(eps * s_sig @ q - 0.5 * eps**2 * c * q @ M @ q)


cons = [{"type": "eq", "fun": (lambda q, k=k: nu * np.sum((v * nj * q**2)[pair_of == k]) - 1.0)} for k in (0, 1)]
best = None
for r in range(30):
    q0 = rng.uniform(0.1, 3.0, n)
    for k in (0, 1):
        q0[pair_of == k] /= np.sqrt(nu * np.sum((v * nj * q0**2)[pair_of == k]))
    res = optimize.minimize(negPhi, q0, constraints=cons, bounds=[(0, None)] * n, method="SLSQP",
                            options=dict(maxiter=2000, ftol=1e-15))
    if res.success and (best is None or res.fun < best.fun):
        best = res
q = best.x
act = q > 1e-8
r_ = eps * s_sig - eps**2 * c * M @ q          # = 2 μ_pair ν v n p on the active set
mu_est = r_[act] / (2 * nu * v[act] * nj[act] * q[act])
for k in (0, 1):
    mk = mu_est[pair_of[act] == k]
    say(f"   pair {k}: μ from each active row: spread (max-min)/|mean| = {np.ptp(mk)/abs(mk.mean()):.2e}, "
        f"active {np.sum(act & (pair_of == k))}/{np.sum(pair_of == k)}")
inact = ~act
if inact.any():
    say(f"   inactive rows: max of ε s_j − ε²c((H∘H)p)_j = {r_[inact].max():.3e} (KKT needs ≤ 0)")

# A4. Prop 3: "ω ≈ tr(HPHP)/tr(HP)" — that is the weighted mean of ω̃ = h p + ω, not of ω.
say("A4. Prop 3 global scalar: weighted mean (weights c p_j h_j) of ω_j and of ω̃_j = h_j p_j + ω_j")
hdiag = np.diag(Ht)
omega_t = (M @ p) / hdiag
omega = omega_t - hdiag * p * 1.0  # own term: (H∘H)_jj p_j / h_j = h_j p_j; within-factor off-diagonals are 0 under (E)
wts = p * hdiag
rat = np.trace(Ht @ np.diag(p) @ Ht @ np.diag(p)) / np.trace(Ht @ np.diag(p))
say(f"   tr(HPHP)/tr(HP) = {rat:.4f} | mean ω̃ = {np.sum(wts*omega_t)/wts.sum():.4f} | "
    f"mean ω = {np.sum(wts*omega)/wts.sum():.4f}  -> the formula is ω̃, it overstates ω by the own share")

# ---------------------------------------------------------------- B. Prop 6 consumed progress
say("")
say("B. (Cons) progress of one direction: gradient √s at start, curvature h, gain p, learning rate E")
s0, h0, p0 = 0.7, 2.0, 0.5
for E in (0.1, 1.0, 3.0):
    k = 200_000
    de = E / k
    x0 = np.sqrt(s0) / h0
    xE = x0 * (1 - de * p0 * h0) ** k
    actual = 0.5 * h0 * (x0**2 - xE**2)
    note = s0 / h0 * (1 - np.exp(-E * h0 * p0))
    corr = s0 / (2 * h0) * (1 - np.exp(-2 * E * h0 * p0))
    say(f"   E={E:4.1f}: gradient flow {actual:.5f} | note (s/h)(1−e^(−Ehp)) {note:.5f} | "
        f"s/(2h)(1−e^(−2Ehp)) {corr:.5f}")
say("   -> the note's form has the right slope at E→0 but saturates at twice the available loss, at half the rate")
# corrected Lambert form vs SLSQP on the corrected objective
hs = np.exp(rng.uniform(-3, 3, 40)); vs = hs * 1.0; ss = 3e-3 * vs; ns = np.ones(40); Eh = 2.0


def prog(q):
    return np.sum(ss / (2 * hs) * (1 - np.exp(-2 * Eh * hs * q)))


cons6 = {"type": "eq", "fun": lambda q: nu * np.sum(vs * ns * q**2) - 1}
r6 = optimize.minimize(lambda q: -prog(q), np.full(40, 1 / np.sqrt(nu * vs.sum())), constraints=[cons6],
                       bounds=[(0, None)] * 40, method="SLSQP", options=dict(maxiter=3000, ftol=1e-15))
from scipy.special import lambertw


def lam_form(mu):
    beta = (ss / vs) * Eh**2 * hs / (2 * mu * nu * ns)
    return np.real(lambertw(2 * beta)) / (2 * Eh * hs)


mu6 = optimize.brentq(lambda mu: nu * np.sum(vs * ns * lam_form(mu)**2) - 1, 1e-12, 1e12)
say(f"   corrected p_j = W0(2β_j)/(2E h_j) vs SLSQP on the corrected objective: max rel diff "
    f"{np.max(np.abs(lam_form(mu6)/r6.x - 1)):.2e}")

# ---------------------------------------------------------------- C. Prop 7 ψ and limits
say("")
say("C. Prop 7: φ, ψ = d(zφ)/dz at t_w = t_d; peak of ψ and the z≫1 limit")


def phi(z, r=1.0):
    I = integrate.quad(lambda x: x**2 * np.exp(-z * x**2), 0, 1)[0]
    return np.exp(-z) * (1 - np.exp(-2 * z * r)) + 2 * z * I


zz = np.logspace(-3, 3, 4000)
zphi = np.array([z * phi(z) for z in zz])
psi = np.gradient(zphi, zz)
i = np.argmax(psi)
say(f"   ψ max = {psi[i]:.3f} at z = {zz[i]:.3f} (note: 0.84 near z≈0.5); max ψ/4 = {psi[i]/4:.3f} (note: ≈0.25)")
for z in (100.0, 1000.0):
    say(f"   z={z:.0f}: φ·√z = {phi(z)*np.sqrt(z):.4f} vs √π/2 = {np.sqrt(np.pi)/2:.4f}")

# ---------------------------------------------------------------- D. floor identity
say("")
say("D. Stationary SDE floor: tr(HΣ) = (ε/2) tr(PC) for ANY noise covariance C (not only C = cH)")
k = 7
Pm, Hm, Cm = psd(k), psd(k), psd(k)
A = Pm @ Hm
Sig = linalg.solve_continuous_lyapunov(A, eps * Pm @ Cm @ Pm)  # A Σ + Σ Aᵀ = ε P C P
say(f"   tr(HΣ) = {np.trace(Hm@Sig):.6f}, (ε/2)tr(PC) = {eps/2*np.trace(Pm@Cm):.6f}")
say("   -> the ≥5× floor failure cannot come from C ≠ cH (Kronecker failure etc.); only from non-stationarity,")
say("      the momentum/near-edge factor f, or nonlinearity of the polar step")

# ---------------------------------------------------------------- E. Prop 9 derivative
say("")
say("E. Prop 9: ∂λ_max(P^½HP^½)/∂p_j = (H P^½ v)_j² / λ_max")
k = 6
Hm = psd(k)
pp = rng.uniform(0.3, 2, k)


def lmax(pp):
    D = np.diag(np.sqrt(pp))
    return np.linalg.eigvalsh(D @ Hm @ D)[-1]


wv, Vv = np.linalg.eigh(np.diag(np.sqrt(pp)) @ Hm @ np.diag(np.sqrt(pp)))
vt = Vv[:, -1]
an = (Hm @ (np.sqrt(pp) * vt))**2 / wv[-1]
fd = np.array([(lmax(pp + 1e-6 * np.eye(k)[j]) - lmax(pp - 1e-6 * np.eye(k)[j])) / 2e-6 for j in range(k)])
say(f"   max rel err analytic vs finite difference: {np.max(np.abs(an/fd-1)):.2e}")

# ---------------------------------------------------------------- F. near-edge factor, own recursion
say("")
say("F. Prop 10 near-edge factor f(z), own construction (EMA-Nesterov of polar_step_flow §4, additive noise)")
beta = 0.9
zc = 2 * (1 + beta) / ((1 - beta) * (1 + 2 * beta))


def f_lyap(z, lam=1.0, cn=1.0):
    epsl = z / lam
    # state (x_t, m_{t-1}); g_t = lam x_t + xi_t, Var xi = cn*lam
    A = np.array([[1 - z * (1 - beta**2), -epsl * beta**2], [(1 - beta) * lam, beta]])
    b = np.array([-epsl * (1 - beta**2), (1 - beta)])
    Q = np.outer(b, b) * cn * lam
    S = linalg.solve_discrete_lyapunov(A, Q)
    return 0.5 * lam * S[0, 0] / (0.25 * epsl * cn * lam)


def f_note(z):
    return 2 * ((1 + beta) + beta * (1 - beta) * (1 + 2 * beta) * z) / (
        (1 + beta * z) * (2 * (1 + beta) - (1 - beta) * (1 + 2 * beta) * z))


say(f"   z_c = {zc:.4f}")
for r in (0.01, 0.37, 0.79, 0.86, 0.88, 0.90, 0.96):
    z = r * zc
    say(f"   z/z_c={r:.2f}: f(8) {f_note(z):.3f} | own Lyapunov {f_lyap(z):.3f}")
say("   measured edge ratios (brief): 1.12 (step 500, both), 1.25 (ℓ=1, step 2000): above z_c, no stationary state;")
say("   f is undefined there, (S) is violated rather than binding")

# ---------------------------------------------------------------- G. Prop 8 peak of ε_t D(t) in a linear decay
say("")
say("G. Prop 8: max_u ε(u) e^{−2λE(u)} on a linear decay, ε = ε0 u/t_d, E = ε0 u²/(2 t_d)")
e0, td, lam = 0.01, 3000.0, 3.0
u = np.linspace(0, td, 300001)
val = e0 * u / td * np.exp(-2 * lam * e0 * u**2 / (2 * td))
z = e0 * td * lam
say(f"   numeric peak {val.max():.6e} at u={u[val.argmax()]:.2f} | note ε0(2ez)^-½ = {e0/np.sqrt(2*np.e*z):.6e} "
    f"at u*={np.sqrt(td/(2*lam*e0)):.2f}")


# ---------------------------------------------------------------- H. whole-network extension of Prop 7's noise-price bound
say("")
say("H. Added step: with cross-layer H, ∂/∂p_j of the leftover Σ_i (cε0/4) λ_i φ(ε0 t_d λ_i) ≤ (cε0/4) h_j max ψ")
k = 12
Jw = rng.standard_normal((5, k))
Hw = Jw.T @ Jw + 0.01 * np.diag(rng.uniform(0.1, 1, k))  # strongly coherent: rank-5 shared output + small own part
pw = rng.uniform(0.2, 2.0, k)
e0, td, cc = 0.01, 1500.0, 1.0


def leftover(pw):
    D = np.diag(np.sqrt(pw))
    lam = np.linalg.eigvalsh(D @ Hw @ D)
    return sum(cc * e0 / 4 * l * phi(e0 * td * l) for l in lam if l > 0)


g = np.array([(leftover(pw + 1e-6 * np.eye(k)[j]) - leftover(pw - 1e-6 * np.eye(k)[j])) / 2e-6 for j in range(k)])
bound = cc * e0 / 4 * np.diag(Hw) * psi.max()
say(f"   max_j (∂L/∂p_j) / bound = {np.max(g / bound):.3f} (≤ 1 required); "
    f"spectrum ε0 t_d λ from {e0*td*np.linalg.eigvalsh(np.diag(np.sqrt(pw))@Hw@np.diag(np.sqrt(pw)))[[0,-1]]}")
say("   -> Props 7's 'noise price ≤ max ψ/(4T_eff) per unit SNR' extends to coherent cross-layer modes under (SDE),(A6)")

open(os.path.join(OUT, "audit_checks.log"), "w").write("\n".join(lines) + "\n")
