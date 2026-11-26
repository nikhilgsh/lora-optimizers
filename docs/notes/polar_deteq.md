# Deterministic equivalent for the polar-step direction error

Code: `lora_playground/polar_deteq.py` (`polar_deteq(T, Qh, r)`), tests `tests/test_polar_deteq.py`, validation `python scripts/polar_deteq_validate.py`.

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
