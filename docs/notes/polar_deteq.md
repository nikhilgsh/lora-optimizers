# Deterministic equivalent for the polar-step direction error

Code: `lora_playground/polar_deteq.py` (`polar_deteq(T, Qh, r)`; T-weighted: `polar_deteq_T(a, r)`, last section), tests `tests/test_polar_deteq.py`, validation `python scripts/polar_deteq_validate.py`.

## Setting

- $T \in \mathbb{R}^{d\times d}$, SPD: true metric. $\hat Q$, SPD: its approximation. $A = T^{1/2}\hat Q^{-1}T^{1/2}$.
- $G \in \mathbb{R}^{r\times d}$, iid $N(0,1)$, $r \le d$, $\rho = r/d$. Momentum $M = GT^{1/2}$.
- Polar step $\Delta(Q) = \mathrm{msign}(MQ^{-1/2})Q^{-1/2}$, so $\Delta(\hat Q) = (GAG^\top)^{-1/2}GAT^{-1/2}$, $\Delta(T) = (GG^\top)^{-1/2}GT^{-1/2}$.
- $J = 1 - \mathbb{E}\cos(\Delta(\hat Q),\Delta(T))$, $\cos(X,Y) = \mathrm{tr}(XY^\top)/(\|X\|_F\|Y\|_F)$.
- $A = U\,\mathrm{diag}(a)\,U^\top$; $w_j = (U^\top T^{-1}U)_{jj}$ (the $T^{-1}$ weight of $A$'s $j$-th eigenvector).

## Result

$$J_{\rm deteq} = 1 - \frac{N}{\sqrt{P_{\hat Q}\,P_T}},\quad
N = \sum_j a_j w_j\, h(a_j),\quad
P_{\hat Q} = \sum_j \frac{a_j^2 w_j\,\tau}{1+\tau a_j},\quad
P_T = \rho\sum_j w_j = \rho\,\mathrm{tr}\,T^{-1},$$

where $N \approx \mathbb{E}\,\mathrm{tr}(\Delta(\hat Q)\Delta(T)^\top)$, $P_{\hat Q} \approx \mathbb{E}\|\Delta(\hat Q)\|_F^2$, $P_T = \mathbb{E}\|\Delta(T)\|_F^2$ (exact), and

- $\tau > 0$ solves $\sum_j \tau a_j/(1+\tau a_j) = r$ (for $r = d$: $\tau/(1+\tau a) \to 1/a$);
- $m_A(t) > 0$ solves $t\,m + \sum_j a_j m/(1+a_j m) = r$; $m_I(s) = 2r/\bigl(b + \sqrt{b^2+4sr}\bigr)$, $b = s+d-r$ (the $A = I$ case);
- $S_0(t) = \sum_k 1/(1+a_k m_A(t))$;
- $$h(a) = \frac{1}{\pi^2}\int_0^\infty\!\!\int_0^\infty \frac{(st)^{-1/2}\, m_A(t)}{\bigl(s(1+m_I(s)) + S_0(t)\bigr)\bigl(1+a\,m_A(t)\bigr)}\,ds\,dt .$$

$J$ depends on $(T,\hat Q)$ only through the pairs $(a_j, w_j)$.

## Derivation

1. **Reduction to diagonals (exact).** In $A$'s eigenbasis the columns $g_j$ of $GU$ are iid $N(0,I_r)$, and $GAG^\top = \sum_j a_j g_jg_j^\top$, $GG^\top = \sum_j g_jg_j^\top$ are invariant under $g_j \to -g_j$. Hence for any $C$, $\mathbb{E}\,\mathrm{tr}\bigl(F\,GCG^\top\bigr) = \sum_j C_{jj}\,\mathbb{E}\,g_j^\top F g_j$ with $F$ built from those two matrices. Apply with $C = U^\top AT^{-1}U$ (cross, $C_{jj} = a_jw_j$), $U^\top AT^{-1}AU$ ($a_j^2w_j$), $T^{-1}$.
2. **Norms.** $\mathbb{E}\,G^\top(GG^\top)^{-1}G = \rho I$ exactly (uniform random projection) gives $P_T$. Leave-one-out (Sherman–Morrison, $R_{-j} = (\sum_{k\ne j}a_kg_kg_k^\top)^{-1}$): $g_j^\top(GAG^\top)^{-1}g_j = q_j/(1+a_jq_j)$, $q_j = g_j^\top R_{-j}g_j \approx \mathrm{tr}\,R = \tau$; the identity $\mathrm{tr}\bigl((GAG^\top)^{-1}GAG^\top\bigr) = r$ gives the $\tau$ equation. This is the standard deterministic equivalent $G^\top(GAG^\top)^{-1}G \simeq \tau(I+\tau A)^{-1}$.
3. **Cross term.** $X^{-1/2} = \pi^{-1}\int_0^\infty t^{-1/2}(X+t)^{-1}dt$ for both square roots gives $h(a_j) = \pi^{-2}\iint (st)^{-1/2}\,\mathbb{E}\,g_j^\top R_I(s)R_A(t)g_j\,ds\,dt$, $R_I(s) = (GG^\top+s)^{-1}$, $R_A(t) = (GAG^\top+t)^{-1}$. Rank-one updates are exact:
   $$g_j^\top R_I R_A g_j = \frac{g_j^\top R_I^{(-j)}R_A^{(-j)}g_j}{(1+g_j^\top R_I^{(-j)}g_j)(1+a_jg_j^\top R_A^{(-j)}g_j)} \approx \frac{\Theta(s,t)}{(1+m_I(s))(1+a_jm_A(t))},$$
   with $\Theta = \mathrm{tr}(R_IR_A)$, $m_I = \mathrm{tr}R_I$, $m_A = \mathrm{tr}R_A$. Closing $\Theta$: $sR_I = I - R_IGG^\top$ gives $s\Theta = m_A - \sum_j g_j^\top R_AR_Ig_j$, and the same rank-one step yields $\Theta = m_A(1+m_I)/\bigl(s(1+m_I)+S_0\bigr)$. Substituting gives $h$.

**Approximations.** Only quadratic-form concentration ($g^\top Bg \approx \mathrm{tr}B$ for $B$ independent of $g$) and $\Theta^{(-j)} \approx \Theta$, i.e. leading order in $1/d$ with $\rho$ fixed. No small-$\rho$, commuting or $A \approx I$ assumption; the two-resolvent cross term is closed exactly at this order. Not proved rigorously (no error bound); $J$ is also approximated by the ratio of expectations (cos concentrates). Numerically the error is $\le 0.0025$ in $J$ at $d \ge 128$ (table).

**Exact checks.** $A = cI$ ($\hat Q \propto T$): $h \equiv \rho/\sqrt c$ to $10^{-8}$ (test), so $J = 0$. $r = d$: $P_{\hat Q} = \mathrm{tr}(T\hat Q^{-2})$ deterministically.

**Numerics.** Both integrals in $u = \log(t/\mathrm{tr}A)$, $\log(s/d)$; integrand $\sim e^{-|u|/2}$, trapezoid with step $0.05$ on $|u| \le 70$. $m_A$ by bisection in $\log m$ (monotone), residual asserted $< 10^{-9}$. float64.

## Small-ρ limit

$\tau \to 0$ with $\tau \approx r/\mathrm{tr}A$, $GAG^\top \approx (\mathrm{tr}A)I$, $GG^\top \approx dI$: $P_{\hat Q} \to \tau\sum a_j^2w_j$, $N \to r\sum a_jw_j/\sqrt{d\,\mathrm{tr}A}$, so
$$J \to J_w = 1 - \frac{\sum_j a_jw_j}{\sqrt{\sum_j a_j^2w_j\sum_j w_j}} = 1 - \frac{\mathrm{tr}\,\hat Q^{-1}}{\sqrt{\mathrm{tr}(T\hat Q^{-2})\,\mathrm{tr}\,T^{-1}}}.$$
Test: $d = 4000$, $r = 2$, random $(a,w)$: $|J_{\rm deteq} - J_w| < 0.2\%$ of $J_w$.

## Validation (`scripts/polar_deteq_validate.py`, d = 512, 30 draws per cell)

Cases: `comm-lognormal`: $T = \mathrm{diag}(i^{-1})$, $\hat Q = T\,\mathrm{diag}(e^{0.7z_i})$. `comm-sqrt`: $\hat Q = T^{1/2}$. `diag+rank{k}`: $T = D_0^{1/2}O\,\mathrm{diag}(i^{-0.8})O^\top D_0^{1/2}$ ($O$ Haar, $D_0$ log-normal, σ = 1), $\hat Q = D^{1/2}(I + U(K-I)U^\top)D^{1/2}$, $D = \mathrm{diag}(T)$, $(U,K)$ top-$k$ eigenpairs of $D^{-1/2}TD^{-1/2}$. $J_{MC}$ = mean of $1-\cos$ over draws ± standard error.

| ρ | case | $J_{MC}$ | $J_{\rm deteq}$ | $J_w$ |
|---|---|---|---|---|
| 0.03 | comm-lognormal | 0.1745 ± 0.0006 | 0.1748 | 0.1804 |
| 0.03 | comm-sqrt | 0.0566 ± 0.0003 | 0.0561 | 0.0568 |
| 0.03 | diag+rank0 | 0.2708 ± 0.0016 | 0.2721 | 0.3017 |
| 0.03 | diag+rank8 | 0.2036 ± 0.0010 | 0.2056 | 0.2155 |
| 0.125 | comm-lognormal | 0.1582 ± 0.0002 | 0.1585 | 0.1804 |
| 0.125 | comm-sqrt | 0.0522 ± 0.0001 | 0.0522 | 0.0568 |
| 0.125 | diag+rank0 | 0.2170 ± 0.0005 | 0.2178 | 0.3017 |
| 0.125 | diag+rank8 | 0.1776 ± 0.0005 | 0.1780 | 0.2155 |
| 0.25 | comm-lognormal | 0.1403 ± 0.0001 | 0.1404 | 0.1804 |
| 0.25 | comm-sqrt | 0.0459 ± 0.0001 | 0.0461 | 0.0568 |
| 0.25 | diag+rank0 | 0.1749 ± 0.0002 | 0.1752 | 0.3017 |
| 0.25 | diag+rank8 | 0.1489 ± 0.0002 | 0.1493 | 0.2155 |
| 0.5 | comm-lognormal | 0.1102 ± 0.0001 | 0.1102 | 0.1804 |
| 0.5 | comm-sqrt | 0.0342 ± 0.0000 | 0.0342 | 0.0568 |
| 0.5 | diag+rank0 | 0.1199 ± 0.0001 | 0.1200 | 0.3017 |
| 0.5 | diag+rank8 | 0.1057 ± 0.0001 | 0.1058 | 0.2155 |
| 1.0 | comm-lognormal | 0.0630 ± 0.0000 | 0.0630 | 0.1804 |
| 1.0 | comm-sqrt | 0.0149 ± 0.0000 | 0.0149 | 0.0568 |
| 1.0 | diag+rank0 | 0.0547 ± 0.0000 | 0.0547 | 0.3017 |
| 1.0 | diag+rank8 | 0.0488 ± 0.0000 | 0.0488 | 0.2155 |

$d = 128$ (200 draws) and $d = 256$ (80 draws), same cases and ρ: $\max|J_{\rm deteq} - J_{MC}| = 0.0025$ and $0.0019$; rerun the script for the full table.

**Reading.** $J_w$ overstates $J$ for every case here and the gap grows with ρ: at ρ = 0.03 by 0–11%, at ρ = 0.125 by 9–39%, at ρ = 0.5 by 1.6–2.5×. $J_w$ also misses that a better $\hat Q$ (rank 8 vs 0) gains less at large ρ: the reduction in $J$ is 0.086 by $J_w$ vs 0.014 by $J_{MC}$ at ρ = 0.5.

## T-weighted geometry

Code: `polar_deteq_T(a, r)` with `a = spectrum_A(T, Qh)`; `polar_mc` scores the same draws both ways (`J_T`, `num_T`, `norm_Q_T`, `norm_T_T`); validation `python scripts/polar_deteq_validate.py --geom T`, gain table `--gain`.

**Setting.** Same $G$, $M$, $\Delta(\cdot)$ as above. Inner product $\langle X,Y\rangle_T = \mathrm{tr}(XTY^\top)$ (the loss-relevant geometry when $T$ is Gauss–Newton); $J_T = 1-\mathbb{E}\cos_T(\Delta(\hat Q),\Delta(T))$. Write $X = GAG^\top$, $Y = GG^\top$ (both $r\times r$).

**Exact cancellation.** The $T^{-1/2}$ factors of both steps meet $T$:
$$\Delta(\hat Q)\,T\,\Delta(T)^\top = X^{-1/2}GAG^\top Y^{-1/2} = X^{1/2}Y^{-1/2},\qquad
\|\Delta(\hat Q)\|_T^2 = \mathrm{tr}(X^{-1}GA^2G^\top),\qquad \|\Delta(T)\|_T^2 = r .$$
Rotating $G \to GU$ leaves the law of $G$ unchanged, so $J_T$ depends on $A$'s eigenvalues $a_j$ only, with no $w_j$. Checked on one draw to $10^{-10}$ (`test_T_weighted_cancellation_exact`).

**Result.** The three traces are the Frobenius ones with every $w_j = 1$ (derivation step 1 with $C = \mathrm{diag}(a)$, $\mathrm{diag}(a^2)$, $I$), so the same $\tau$ and $h$ apply:
$$J_{T,\rm deteq} = 1 - \frac{\sum_j a_j\,h(a_j)}{\sqrt{r\,\sum_j a_j^2\,\tau/(1+\tau a_j)}},\qquad \sum_j \frac{\tau a_j}{1+\tau a_j} = r .$$
The numerator approximates $\mathbb{E}\,\mathrm{tr}(X^{1/2}Y^{-1/2})$, the second factor under the root $\mathbb{E}\|\Delta(\hat Q)\|_T^2$; $\mathbb{E}\|\Delta(T)\|_T^2 = r$ is exact. No approximation is added beyond the Frobenius ones (quadratic-form concentration, $\Theta^{(-j)}\approx\Theta$, ratio of expectations).

**Checks.**
- $A = cI$: $h \equiv \rho/\sqrt c$ and $\tau c/(1+\tau c) = \rho$, so numerator $r\sqrt c$, $\mathbb{E}\|\Delta(\hat Q)\|_T^2 = rc$, $J_T = 0$ (test, $10^{-8}$).
- Small ρ: $\tau \approx r/\mathrm{tr}A$, numerator $\to r\,\mathrm{tr}A/\sqrt{d\,\mathrm{tr}A}$, $\mathbb{E}\|\Delta(\hat Q)\|_T^2 \to r\,\mathrm{tr}A^2/\mathrm{tr}A$, so $J_T \to J_{T,w} = 1 - \mathrm{tr}A/\sqrt{d\,\mathrm{tr}A^2} = 1 - \mathrm{mean}(a)/\mathrm{rms}(a)$ (`metric_oracle.surrogate_jt`). Test: $d = 4000$, $r = 2$, log-normal $a$: $|J_{T,\rm deteq}-J_{T,w}| < 0.2\%$ of $J_{T,w}$.
- $r = d$: $\mathbb{E}\|\Delta(\hat Q)\|_T^2 = \mathrm{tr}A$ exactly. $T = I$: equals `polar_deteq` to $10^{-10}$.
- Numerics: `polar_deteq_T` recomputes the cross-kernel quadrature at twice the step and asserts relative agreement $< 10^{-9}$; $\tau$ and $m_A$ residuals are asserted as before.

**Validation** (`--geom T`, d = 512, 30 draws per cell). $T = D_0^{1/2}O\,\mathrm{diag}(i^{-0.8})O^\top D_0^{1/2}$ as above; a spectrum case sets $\hat Q = T^{1/2}(O'\mathrm{diag}(a)O'^\top)^{-1}T^{1/2}$ with $O'$ Haar, so $A$ does not commute with $T$; two-level $=$ $k$ eigenvalues at 1, the other $d-k$ at $z$; `diag+rank{k}` as in the Frobenius table. $J_{T,MC}$ = mean of $1-\cos_T$ ± standard error, SVD msign, $T$-inner product computed directly (no use of the cancellation).

| ρ | case | $J_{T,MC}$ | $J_{T,\rm deteq}$ | $J_{T,w}$ |
|---|---|---|---|---|
| 0.03 | lognormal(0.7) | 0.2006 ± 0.0009 | 0.2012 | 0.2081 |
| 0.03 | power(i^-1) | 0.6834 ± 0.0008 | 0.6841 | 0.7650 |
| 0.03 | two-level k=8,z=0.3 | 0.0343 ± 0.0006 | 0.0341 | 0.0368 |
| 0.03 | two-level k=d/8,z=3 | 0.0272 ± 0.0002 | 0.0276 | 0.0277 |
| 0.03 | diag+rank0 | 0.5302 ± 0.0014 | 0.5320 | 0.5948 |
| 0.03 | diag+rank8 | 0.3085 ± 0.0012 | 0.3099 | 0.3262 |
| 0.125 | lognormal(0.7) | 0.1808 ± 0.0002 | 0.1813 | 0.2081 |
| 0.125 | power(i^-1) | 0.5625 ± 0.0004 | 0.5632 | 0.7650 |
| 0.125 | two-level k=8,z=0.3 | 0.0269 ± 0.0002 | 0.0270 | 0.0368 |
| 0.125 | two-level k=d/8,z=3 | 0.0272 ± 0.0001 | 0.0272 | 0.0277 |
| 0.125 | diag+rank0 | 0.4225 ± 0.0003 | 0.4230 | 0.5948 |
| 0.125 | diag+rank8 | 0.2659 ± 0.0003 | 0.2662 | 0.3262 |
| 0.25 | lognormal(0.7) | 0.1596 ± 0.0001 | 0.1597 | 0.2081 |
| 0.25 | power(i^-1) | 0.4797 ± 0.0003 | 0.4801 | 0.7650 |
| 0.25 | two-level k=8,z=0.3 | 0.0205 ± 0.0001 | 0.0205 | 0.0368 |
| 0.25 | two-level k=d/8,z=3 | 0.0265 ± 0.0001 | 0.0265 | 0.0277 |
| 0.25 | diag+rank0 | 0.3453 ± 0.0001 | 0.3454 | 0.5948 |
| 0.25 | diag+rank8 | 0.2231 ± 0.0001 | 0.2233 | 0.3262 |
| 0.5 | lognormal(0.7) | 0.1244 ± 0.0001 | 0.1245 | 0.2081 |
| 0.5 | power(i^-1) | 0.3823 ± 0.0002 | 0.3824 | 0.7650 |
| 0.5 | two-level k=8,z=0.3 | 0.0127 ± 0.0000 | 0.0127 | 0.0368 |
| 0.5 | two-level k=d/8,z=3 | 0.0244 ± 0.0000 | 0.0244 | 0.0277 |
| 0.5 | diag+rank0 | 0.2552 ± 0.0001 | 0.2548 | 0.5948 |
| 0.5 | diag+rank8 | 0.1635 ± 0.0001 | 0.1633 | 0.3262 |
| 1.0 | lognormal(0.7) | 0.0717 ± 0.0000 | 0.0717 | 0.2081 |
| 1.0 | power(i^-1) | 0.2807 ± 0.0001 | 0.2806 | 0.7650 |
| 1.0 | two-level k=8,z=0.3 | 0.0058 ± 0.0000 | 0.0058 | 0.0368 |
| 1.0 | two-level k=d/8,z=3 | 0.0143 ± 0.0000 | 0.0143 | 0.0277 |
| 1.0 | diag+rank0 | 0.1621 ± 0.0000 | 0.1621 | 0.5948 |
| 1.0 | diag+rank8 | 0.0938 ± 0.0000 | 0.0938 | 0.3262 |

$\max|J_{T,\rm deteq} - J_{T,MC}|$ over all cases and ρ: 0.0018 at $d = 512$, 0.0055 at $d = 256$ (80 draws), 0.0119 at $d = 128$ (200 draws). The worst cells are ρ = 0.03 ($r = 4, 8$); at ρ ≥ 0.125 the error is ≤ 0.0019 at every $d$. At $d = 128$, $r = 4$, `diag+rank0` with 2000 draws: $J_{MC} = 0.4003 ± 0.0007$, ratio of means 0.4041, $J_{\rm deteq} = 0.4082$, so about half the gap is $\mathbb{E}\cos$ vs the ratio of expectations and half is the $O(1/r)$ bias of the trace equivalents.

**Reading.** Finite ρ compresses $J_T$ most when $A$ has a few large eigenvalues (two-level, 8 at 1 over $z = 0.3$: $J_T$ falls 0.037 → 0.013 from ρ = 0.03 to 0.5 at $d = 512$) and barely when the minority is small ($d/8$ at 1 under $z = 3$: 0.028 → 0.024). Heuristic, not derived: msign equalises the top singular directions of $GA$, which absorbs a set of $\ll r$ large $a_j$ but not a set of small ones.

**Gain compression** (`--gain`, deteq only; d = 512, k = 8; the $T$ of the validation table, i.e. power $i^{-0.8}$). Filler family $\hat Q(z) = D^{1/2}(zI + U(K-z)U^\top)D^{1/2}$: the top-8 eigenpairs of $D^{-1/2}TD^{-1/2}$ kept, every other direction at level $z$; in $A$'s spectrum the kept 8 sit at 1 and the rest at $\lambda_i/z$. "diag" = $k = 0$; $z^*$ minimises each row's own $J$ on a 41-point log grid. "surrogate" rows are $J_{T,w}$ / $J_w$.

| geom | ρ | J(diag) | J(8, z=1) | J(8, z*) | z* | gain diag→(8,1) | gain (8,1)→(8,z*) |
|---|---|---|---|---|---|---|---|
| T | surrogate | 0.5948 | 0.3262 | 0.3242 | 1.665 | 0.2686 | 0.0020 |
| T | 0.125 | 0.4230 | 0.2662 | 0.2658 | 1.243 | 0.1568 | 0.0004 |
| T | 0.5 | 0.2548 | 0.1633 | 0.1633 | 0.928 | 0.0915 | 0.0000 |
| Frobenius | surrogate | 0.2969 | 0.2145 | 0.2144 | 0.802 | 0.0824 | 0.0000 |
| Frobenius | 0.125 | 0.2156 | 0.1764 | 0.1761 | 0.518 | 0.0392 | 0.0003 |
| Frobenius | 0.5 | 0.1185 | 0.1045 | 0.1038 | 0.386 | 0.0141 | 0.0006 |

Same with a steeper $T$ spectrum ($i^{-1.5}$, `--gain_alphas 1.5`):

| geom | ρ | J(diag) | J(8, z=1) | J(8, z*) | z* | gain diag→(8,1) | gain (8,1)→(8,z*) |
|---|---|---|---|---|---|---|---|
| T | surrogate | 0.8724 | 0.6682 | 0.6581 | 2.864 | 0.2042 | 0.0101 |
| T | 0.125 | 0.7239 | 0.5634 | 0.5633 | 1.242 | 0.1605 | 0.0001 |
| T | 0.5 | 0.6105 | 0.4203 | 0.4199 | 0.752 | 0.1902 | 0.0004 |
| Frobenius | surrogate | 0.7595 | 0.6125 | 0.6124 | 0.385 | 0.1470 | 0.0002 |
| Frobenius | 0.125 | 0.5417 | 0.4952 | 0.4898 | ≤ 0.005 (edge) | 0.0465 | ≥ 0.0054 |
| Frobenius | 0.5 | 0.3145 | 0.3011 | 0.2947 | ≤ 0.005 (edge) | 0.0134 | ≥ 0.0065 |

Fraction of the surrogate's diag→rank-8 gain that survives:

| T spectrum | geom | ρ = 0.125 | ρ = 0.5 |
|---|---|---|---|
| $i^{-0.8}$ | T | 58% | 34% |
| $i^{-0.8}$ | Frobenius | 48% | 17% |
| $i^{-1.5}$ | T | 79% | 93% |
| $i^{-1.5}$ | Frobenius | 32% | 9% |

The MC rows of the validation table agree for $i^{-0.8}$, T geometry (gain 0.1566 at ρ = 0.125, 0.0917 at ρ = 0.5). Finite ρ compresses the rank-8 gain less in the $T$ geometry than in Frobenius on both spectra, and on the steeper one barely at all; the compression is not monotone in ρ there (79% → 93%). The filler level $z$ is worth ≤ 0.002 in the $T$ geometry at finite ρ although the surrogate credits it up to 0.010, and $z^*$ drifts with ρ ($T$: 1.66 → 0.93 and 2.86 → 0.75), so the surrogate's $z^*$ is not the finite-ρ one. Two spectra, one $T$ draw each: a trend, not a law.

