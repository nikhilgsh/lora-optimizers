# The criterion linear in the second moment for the diagonal plus rank-$k$ d-side family

Setting, family and yardstick are those of `docs/notes/dside_metric_derivation.md`: one side of width $d$, row blocks
$Z_s\in\mathbb R^{r\times d}$ with $S_s:=Z_s^\top Z_s$, target $T$ the time-averaged population second moment, inverse
metric $X=D^{-1/2}YD^{-1/2}$ with $Y=wP+UK^{-1}U^\top$, $P=I-UU^\top$, and $C:=D^{-1/2}TD^{-1/2}$. We write
$\ell:=1/w$ for the level on the covariance side and $\beta$ for the decay of the running average, $\rho:=1-\beta$.

## 1. Criterion and the convention the step applies

$$\mathcal K(X)\;:=\;\operatorname{tr}(XT)-\log\det X \;=\; \operatorname{tr}(YC)-\log\det Y+\sum_j\log D_j . \tag{K1}$$

$\mathcal K$ is convex in $X$ with minimizer $T^{-1}$, and equals $2\,\mathrm{KL}\bigl(N(0,T)\,\|\,N(0,X^{-1})\bigr)$ up
to a constant. For the family, $\log\det Y=(d-k)\log w-\sum_i\log K_i$.

**Which power the optimizer applies.** The step is $\operatorname{msign}(C_B^{-1/2}\hat M\hat Q^{-1/2})\,\hat Q^{-1/2}$
(`lora_playground/optim.py:5473-5475`): the rank part enters as $I+U(K^{-1/2}-I)U^\top$ (`optim.py:9269`,
`_dside_kpow` at `optim.py:9326-9331`), once before the polar factor and once after (`A_in`, `A_out`,
`optim.py:9576-9577`), at the default `lowrank_dside_power=1.0` (`optim.py:5523`). The applied inverse metric is
therefore $Y$ itself, the convention of (K1) and of the yardstick $J$.

PSGD's criterion $\operatorname{tr}(PT)+\operatorname{tr}(P^{-1})$ has minimizer $P=T^{-1/2}$. It matches the step
only at `lowrank_dside_power=0.5`. For $P=D^{-1/2}YD^{-1/2}$ it reads
$\operatorname{tr}(YC)+\sum_jD_j\bigl[\ell(1-l_j)+\sum_iU_{ji}^2K_i\bigr]$ with $l_j:=\sum_iU_{ji}^2$, also linear in
$T$, with conditions $\ell^2=\operatorname{tr}(PC)/\sum_jD_j(1-l_j)$ and $K_i^2=u_i^\top Cu_i/u_i^\top Du_i$. These
two formulas are *not verified* numerically and the criterion was not replayed. Everything below is (K1).

## 2. Stationarity in the family

**Proposition 1.** Let $c_i:=u_i^\top Cu_i$ and $a_j:=(YC)_{jj}$. At an interior point of the family, $\mathcal K$ is
stationary if and only if

1. *level:* $\ell=\operatorname{tr}(PC)/(d-k)$;
2. *weights:* $K_i=c_i$;
3. *diagonal:* $a_j=1$ for every $j$;
4. *directions out of the span:* $PCU(K^{-1}-wI)=0$;
5. *directions inside the span:* $(U^\top CU)_{ij}(K_i^{-1}-K_j^{-1})=0$ for $i\ne j$.

Items 1 and 2 are the unique minimizers over $(w,K)$ at *any* fixed $U$ and $D$, invariant or not.

*Proof.* With $\eta_i:=K_i^{-1}$, $\operatorname{tr}(YC)=w\operatorname{tr}(PC)+\sum_i\eta_ic_i$, so
$\partial_w\mathcal K=\operatorname{tr}(PC)-(d-k)/w$ and $\partial_{\eta_i}\mathcal K=c_i-1/\eta_i$, and $\mathcal K$
is strictly convex in $(w,\eta)$. For $D\mapsto De^{\Delta}$, $\mathrm d\operatorname{tr}(XT)=-\sum_j\Delta_j(XT)_{jj}$
and $\mathrm d(-\log\det X)=\sum_j\Delta_j$, and $XT$ has the diagonal of $YC$. $\log\det Y$ does not depend on $U$,
and $\mathrm d\operatorname{tr}(YC)=2\operatorname{tr}\bigl(\delta U^\top CU(K^{-1}-wI)\bigr)$; inserting
$\delta U=P\,\delta U$ and $\delta U=U\Omega$ with $\Omega$ skew gives items 4 and 5. ∎

Three differences from the quadratic objective $L=\lVert I-T^{1/2}XT^{1/2}\rVert_F^2$ of the note.

- **Level.** At an invariant basis with complement sums $S_1,S_2$, (K1) gives $\ell=S_1/(d-k)$, the arithmetic mean of
  the complement's eigenvalues. $L$ gives $\ell=S_2/S_1$, their self-weighted mean, which is at least as large by
  the Cauchy–Schwarz inequality. (K1)'s complement therefore gets the larger inverse weight.
- **Weights and level hold at any basis** and need only the linear statistics $c_i$ and $\operatorname{tr}(PC)$. $L$'s
  need the quadratic statistics $b,e,g$ of the note's (6).
- **Diagonal.** $a_j=1$ is linear in $T$. $L$'s condition is $a_j=b_j$ with $b_j=(YCYC)_{jj}$.

Summing $a_j=1$ over $j$ gives $\operatorname{tr}(YC)=d$, which items 1 and 2 already imply; this is the gauge
$D\mapsto cD$, $Y\mapsto cY$. At fixed $Y$, $\mathcal K=g^\top(Y\circ C)g-2\sum_j\log g_j$ in $g:=D^{-1/2}$, convex
because $Y\circ C\succeq0$.

**Proposition 2 (selection).** At an invariant basis with $K=\Lambda$ and the level of item 1, for a complement
index set $I$ with $|I|=d-k$,

$$\mathcal K-d-\log\det T\;=\;(d-k)\Bigl[\log\frac1{d-k}\sum_{i\in I}\lambda_i-\frac1{d-k}\sum_{i\in I}\log\lambda_i\Bigr]
\;=\;\sum_{i\in I}f(\lambda_i/\ell),\qquad f(x):=x-1-\log x .$$

The optimal retained set is the $k$ largest $f(\lambda_i/\ell^\star)$ at its own level $\ell^\star$. It consists of the
$j$ smallest and the $k-j$ largest eigenvalues for some $0\le j\le k$, so a scan over $j$ is exact.

*Proof.* $\operatorname{tr}(YC)=d$ and $\log\det Y=-(d-k)\log\ell-\sum_{i\notin I}\log\lambda_i$ give the first
equality; the second uses $\sum_{i\in I}\lambda_i/\ell=d-k$. For a fixed level $\ell$ not at its optimum the value is
$\sum_{i\in I}f(\lambda_i/\ell)$ plus terms independent of $I$, so the joint minimum over $(I,\ell)$ has $I$ optimal
for $\ell^\star$. $f$ is convex with minimum at $1$, so the largest $f$ values sit at the two ends of the spectrum. ∎

**Relation to polon.** Polon retains the $k$ largest $f(\lambda)$ at level 1 in the coordinates $D=\operatorname{diag}T$,
with $K$ the Ritz values. $D=\operatorname{diag}T$, $\ell=1$ is the exact (K1) optimum of the family with $k=0$.
Polon is therefore one block-coordinate pass of (K1) in the order $D$ (for $k=0$), then $(U,K)$ at $\ell=1$, with
neither the level nor the diagonal re-solved once $U$ exists. With $\operatorname{diag}C=1$ the mean of all
eigenvalues is 1 and the complement mean $\ell^\star$ is below 1 when the retained set is the top.

## 3. One-block stochastic gradients

With $\tilde Z:=Z_sD^{-1/2}$, $V:=\tilde ZU$, $\hat c_i:=\lVert Ve_i\rVert^2$, $\hat a:=\lVert\tilde Z\rVert_F^2-\lVert V\rVert_F^2$
and $\hat a_j:=\bigl[(w\tilde Z+V(K^{-1}-wI)U^\top)\circ\tilde Z\bigr]^\top\mathbf 1$,

$$\partial_w\hat{\mathcal K}=\hat a-\frac{d-k}{w},\qquad \partial_{\eta_i}\hat{\mathcal K}=\hat c_i-K_i,\qquad
\partial_U\hat{\mathcal K}=2\,\tilde Z^\top V(K^{-1}-wI),\qquad \partial_{\log D_j}\hat{\mathcal K}=1-\hat a_j .$$

Each is linear in $S_s$, so its expectation at parameters that do not depend on block $s$ is the exact gradient at
$\mathbb E S_s$. No product of two updates occurs. The cost is two $d\,r\,k$ products for $(w,K,U)$ and one more for
$\hat a_j$.

## 4. The online rule and its step size

Let $\Sigma_{\text{model}}:=D^{1/2}(\ell P+UKU^\top)D^{1/2}=X^{-1}$ and define the one-step target

$$\Sigma_s\;:=\;\beta\,\Sigma_{\text{model}}+\rho\,S_s .$$

This is the running average's own recursion with the unstored average replaced by the model of it. The rule takes,
for each block of parameters, its minimizer of $\mathcal K(\,\cdot\,;\Sigma_s)$ with the others fixed, with every
statistic of block $s$ evaluated at the parameters fixed before block $s$:

$$K_i\leftarrow\beta K_i+\rho\,\hat c_i,\qquad
\ell\leftarrow\frac{\beta\bigl[(d-k)\ell+\textstyle\sum_iK_i\bigr]+\rho\lVert\tilde Z\rVert_F^2-\sum_iK_i^{\text{new}}}{d-k},\qquad
D_j\leftarrow D_j(\beta+\rho\,\hat a_j),\qquad U\leftarrow\operatorname{qr}\bigl(UK+\tfrac\rho\beta\tilde Z^\top V\bigr).$$

- **Weights and level: exact, no rate.** By Proposition 1 the minimizer over $(w,K)$ at fixed $U,D$ is linear in the
  target, so it is the running average, at decay $\beta$, of the per-block minimizers.
- **Directions: one orthogonal-iteration step on $\Sigma_s$**, since $\Sigma_sU/\beta=UK+(\rho/\beta)\tilde Z^\top V$
  in whitened coordinates. For $K_i>\ell$ the map $U\mapsto\operatorname{tr}(Y\Sigma_s)$ at fixed $(w,K)$ is concave
  in $U$, so the polar factor of $\Sigma_sU(wI-K^{-1})$ would be a majorize–minimize step. The rule takes the QR
  factor of $\Sigma_sU$ instead, which is not that step, and its monotonicity is not proved. A Cholesky-orthonormalized
  variant of the same displacement did not raise the one-step criterion in 200 of 200 random states of the self-test;
  the QR variant was not checked there. The exact
  minimizer over $U$ is, to first order, the same displacement divided by $K_i-\ell$ instead of $K_i$; it is singular
  at $K_i=\ell$. Nothing sets a scale other than $\rho/\beta$.
- **Diagonal: a gradient step in $\log D$ of length $\rho$**, exact for $k=0$, where it is the raw-diagonal running
  average. It is *not* a descent step of $\mathcal K(\,\cdot\,;\Sigma_s)$ in general: it raised the one-step criterion
  in 191 of 200 random states. The curvature in $\log D$ is $H=\tfrac12(Y\circ C+\operatorname{diag}a)$, and with
  $C=Y^{-1}$ it is $\tfrac12(I+Y\circ Y^{-1})\succeq I$, with diagonal up to order $K_i/\ell$ on coordinates split
  between $U$ and its complement. Stability of the mean recursion needs $\rho\,\lambda_{\max}(H)<2$. A rate beyond
  $\beta$ is therefore needed for this block alone if monotonicity is required; the derived candidate is division by
  the diagonal of $H$ (variant `adf_fD`), which neglects the off-diagonal part of $H$.
- **No selection.** The rule moves a basis continuously. It finds a stationary set, not the set of Proposition 2,
  and a direction with $K_i<\ell$ is moved up the spectrum, which raises $\mathcal K$ until it crosses the level.

## 5. Self term

The log-determinant contains no data and $\operatorname{tr}(YS_s)$ is linear, so no squared one-block noise enters
as long as block $s$ is read at parameters fixed before it. A self term appears only if the weights of block $s$ are
read at the basis already moved by block $s$ (`gs` variants): $u'^\top S_su'$ then contains
$2(\rho/\beta)\lVert PS_su\rVert^2/K$.

Self-test, $d=40$, $k=6$, $r=5$, $\beta=0.98$, stationary Gaussian rows, last 3000 of 6000 updates:

| order | $\operatorname{tr}M/\operatorname{tr}(U^\top CU)$ | $\ell/[\operatorname{tr}(PC)/(d-k)]$ | $\operatorname{tr}(X\Sigma)/d$ | $(\mathcal K-\mathcal K_{\text{dense}})/d$ |
|---|---|---|---|---|
| pre-block parameters | 0.958 | 0.998 | 1.011 | 0.0345 |
| core at the moved basis (`gs`) | 0.974 | 0.964 | 1.036 | 0.0409 |
| batch optimum of the family | | | 1 | 0.0000 |

The weights of the first row sit 4% below the Rayleigh quotients of the current basis; the cause was not isolated.

A different bias does exist: the *minimizer* of an unbiased criterion is not unbiased. Weights read from the same
average the basis was cut from are biased up and the level down. On the replay the held-out scale
$\operatorname{tr}(XT)/d$ of the in-sample closed form is 1.05–1.57 on five sides and 2.2–3.4 on `v_proj.B`. The rule
with diagonal weights has 0.99–1.14 on `up_proj.B`, `gate_proj.B` and `v_proj.B` from step 200 and 0.55–0.88 on the
other three sides, where polon's own scale is 0.39–0.44; the cause of the scale below 1 was not isolated.

## 6. Replay

`scripts/diag/online_linear.py`, six layer-3 sides, polon's sketch and all fits on streams 0–2, score on streams 4, 5,
undamped target, single seed, one replay. $J_\times$ as in the note. $\tilde{\mathcal K}$ is the held-out (K1) per
coordinate at the member's best scale. Paired 2 s.e. of a $J_\times$ difference: `up_proj.B` .005, `down_proj.A` and
`q_proj.A` .007, `gate_proj.B` .008, `q_proj.B` .011, `v_proj.B` .030. `polon` is recomputed here and agrees with
`results/dmm_dirs` within .002.

Columns: *in-sample* = exact top-256 of the dense running average, $K$ its eigenvalues, level by Proposition 1,
then four fixed-point sweeps of the diagonal with $U$ re-extracted. *fresh* = polon's sketch basis with $K$, $\ell$
from the blocks after its refresh (24 at step 250, 49 at step 300). *rule* = `adfd_noD`: the rule of Section 4 from
polon's state at step 64 with the diagonal left at the raw-diagonal running average. *rule + D* = `adfd`.

**Table 1. $J_\times$.**

| side | step | polon | polon + level | one-direction `d1_nm` | in-sample | in-sample + D | fresh | rule | rule + D | F1 | F0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `up_proj.B` | 128 | .425 | .423 | .390 | .410 | .450 | – | .427 | .435 | .390 | .376 |
| | 200 | .399 | .398 | .371 | .394 | .433 | – | .400 | .415 | .374 | .353 |
| | 250 | .394 | .393 | .366 | .384 | .422 | .395 | .387 | .404 | .359 | .342 |
| | 300 | .402 | .401 | .373 | .381 | .418 | .403 | .388 | .406 | – | – |
| `gate_proj.B` | 128 | .170 | .168 | .162 | .160 | .167 | – | .175 | .176 | .158 | .155 |
| | 200 | .150 | .148 | .146 | .145 | .151 | – | .156 | .158 | .145 | .136 |
| | 250 | .144 | .142 | .139 | .135 | .140 | .155 | .145 | .147 | .136 | .123 |
| | 300 | .148 | .145 | .138 | .134 | .135 | .161 | .148 | .150 | – | – |
| `down_proj.A` | 128 | .480 | .482 | .481 | .474 | .486 | – | .479 | .482 | .451 | .453 |
| | 200 | .471 | .472 | .469 | .468 | .480 | – | .472 | .477 | .444 | .445 |
| | 250 | .481 | .481 | .475 | .463 | .476 | .485 | .468 | .474 | .440 | .441 |
| | 300 | .499 | .497 | .487 | .463 | .475 | .501 | .466 | .474 | – | – |
| `q_proj.A` | 128 | .322 | .314 | .273 | .273 | .263 | – | .314 | .305 | .244 | .244 |
| | 200 | .300 | .288 | .261 | .268 | .258 | – | .287 | .276 | .240 | .239 |
| | 250 | .302 | .289 | .262 | .256 | .247 | .294 | .272 | .261 | .226 | .226 |
| | 300 | .328 | .309 | .281 | .264 | .256 | .309 | .278 | .272 | – | – |
| `q_proj.B` | 128 | .362 | .348 | .312 | .346 | .286 | – | .355 | .355 | .274 | .256 |
| | 200 | .348 | .335 | .300 | .340 | .282 | – | .339 | .335 | .270 | .247 |
| | 250 | .348 | .338 | .300 | .329 | .272 | .342 | .331 | .321 | .253 | .234 |
| | 300 | .367 | .352 | .320 | .335 | .277 | .353 | .338 | .787 | – | – |
| `v_proj.B` | 128 | .227 | .191 | .191 | .247 | .264 | – | .197 | .199 | .190 | .227 |
| | 200 | .211 | .169 | .169 | .222 | .235 | – | .169 | .171 | .168 | .194 |
| | 250 | .209 | .169 | .169 | .220 | .235 | .184 | .169 | .169 | .166 | .197 |
| | 300 | .212 | .171 | .175 | .206 | .216 | .180 | .161 | .160 | – | – |

- **Rule against polon.** The largest excess over polon is +.006 (`gate_proj.B`, step 200), below that side's .008.
  The rule is below polon by more than 2 s.e. on `down_proj.A` from step 250, `q_proj.A` at every step, `q_proj.B`
  from step 250, `up_proj.B` from step 250 and `v_proj.B` at every step.
- **Rule against the one-direction algorithm.** At step 250 the rule is above `d1_nm` by .021 on `up_proj.B`, .010 on
  `q_proj.A` and .031 on `q_proj.B`, below it by .007 on `down_proj.A` (that side's 2 s.e.), and within noise on the
  other two. At step 300 the differences are +.015, +.010 (`gate_proj.B`), −.021, −.003, +.018 and −.014.
- **Rule against F1.** The distance at step 250 is .003 to .078 (`v_proj.B` to `q_proj.B`).
- **The diagonal.** Adding (K1)'s per-update diagonal step raises $J_\times$ by .008–.018 on `up_proj.B` and by
  .001–.008 on `gate_proj.B` and `down_proj.A`, lowers it by .006–.011 on `q_proj.A`, and diverges on `q_proj.B`
  between steps 250 and 300.
- **Fresh statistics on polon's basis.** Above polon by .011 and .013 on `gate_proj.B`, more than 2 s.e. With the
  fresh level and polon's own weights the score there is .143, so the honest weights are what raises it.
- **In-sample closed form.** Below polon on five sides and above it on `v_proj.B`. Its basis is the exact
  eigenbasis and polon's is the sketch, so the column does not isolate the statistics.

**Table 2. Held-out (K1), $\tilde{\mathcal K}$, step 250 (lower is better; differences are per coordinate).**

| side | polon | in-sample | fresh | rule | rule + D | F1 | F0 |
|---|---|---|---|---|---|---|---|
| `up_proj.B` | .745 | .742 | .744 | .738 | .720 | .845 | .855 |
| `gate_proj.B` | .961 | .970 | .955 | .955 | .953 | .965 | .955 |
| `down_proj.A` | .256 | .220 | .245 | .229 | .189 | .362 | .380 |
| `q_proj.A` | .274 | .146 | .212 | .194 | .148 | .113 | .122 |
| `q_proj.B` | .343 | .248 | .280 | .267 | .087 | −.129 | −.123 |
| `v_proj.B` | 1.016 | 1.136 | .933 | .927 | .927 | .951 | .981 |

The two criteria rank members differently. F1 and F0, fitted to $J_\times$, are worse than polon on (K1) on
`up_proj.B` and `down_proj.A`, and (K1)'s diagonal lowers $\tilde{\mathcal K}$ on five sides (unchanged on `v_proj.B`)
while raising $J_\times$ on three.

**Table 3. The diagonal each criterion picks at one fixed basis** (exact top-256 of pooled streams 0–3, step 250;
$D_K$ the exact minimizer of (K1), $D_J$ fitted to the cross objective; slope and correlation of
$\log(D/D_0)$, with $h$ the leftover diagonal).

| side | slope on $\log h$: $D_K$ | $D_J$ | correlation | $J_\times$ at $D_0$, $D_K$, $D_J$ (weights fitted to $J$) | $\tilde{\mathcal K}$ at $D_0$, $D_K$, $D_J$ ((K1) weights) |
|---|---|---|---|---|---|
| `up_proj.B` | +.74 | −.87 | −.64 | .390, .421, .366 | .736, .720, .823 |
| `gate_proj.B` | +.75 | −.14 | −.19 | .146, .154, .144 | .967, .966, .970 |
| `down_proj.A` | +.54 | −.08 | −.14 | .451, .461, .446 | .213, .187, .246 |
| `q_proj.A` | +.38 | +.21 | +.93 | .235, .236, .233 | .139, .123, .127 |
| `q_proj.B` | +.36 | +.08 | +.70 | .313, .324, .308 | .246, .115, .202 |
| `v_proj.B` | +.20 | +.28 | +.92 | .165, .169, .178 | 1.081, 1.082, 1.091 |

On the three 8192-wide sides the two diagonals are anticorrelated and each one worsens the other criterion relative
to $D_0$. The disagreement is between the criteria and is not noise of the online rule.

**Selection.** The in-sample scan retains bottom directions on `q_proj.A` (13), `q_proj.B` (83–86) and `v_proj.B`
(38–53) and none on the 8192-wide sides. On blocks after the refresh those directions have median Rayleigh quotient
.05 and .013 of the fresh level on the two `q_proj` sides (in-sample .026 and .006) and .76 on `v_proj.B` (in-sample
.33). Retaining them was not scored separately from the top selection on fresh statistics.

**Other variants** (`results/online_linear/summary.txt`). A $k\times k$ core in place of $k$ weights (`adf*`) is above
polon by .011–.034 on `up_proj.B` and `gate_proj.B`. Fixed-point sweeps $D\leftarrow D\operatorname{diag}(YC)$ at a
fixed $U$ ran away on three sides; the exact minimizer is finite. The Newton-scaled direction step takes steps of
squared norm $10^2$ per column and is above polon by .012–.09 on the three 8192-wide sides.

## 7. Cost per update

| | stored | $d\,r\,k$ products | other |
|---|---|---|---|
| polon | $U$ ($dk$), $K$, sketch ($d(k+p)$), probes | 2 (width $k+p$) | Nyström, Cholesky-QR and an $(k+p)$ eigendecomposition per refresh |
| rule | $U$ ($dk$), $K$, $\ell$, $D$ | 2 | one QR of $d\times k$ per update ($\approx2dk^2$ flops) |
| rule + D | the same | 3 | the same |

No block is stored. Replay wall time per update at $d=8192$, $r=k=256$ on an RTX PRO 6000, unoptimized fp32 with
an fp64 $k\times k$ core: 4.7 ms for the rule against 2.6 ms for polon's sketch update without its refresh.

## Provenance

- Self-test (every formula of Sections 2–5 in float64 at $d=40$, selection by enumeration at $d=10$, $k=3$):
  `python scripts/diag/online_linear.py --selftest`, output in `results/online_linear/selftest.txt`.
- Tables 1, 2: `python scripts/diag/online_linear.py --side <side> --out results/online_linear/<side>.json`
  (members `polon`, `batch_top_D0`, `batch_top_Dfix`, `adfd_noD`, `adfd`, `F1`, `F0`), and
  `--mode fresh --steps 128,132,140,152,164,176,188,200,204,212,224,250,300 --out results/online_linear/<side>_fresh.json`
  (member `fresh_a`); `polon + level` and `d1_nm` are `fam_fwd` and `d1_nm` of `results/dmm_dirs/<side>_s0.json`.
- Table 3 and the selection counts: the `diag_conflict` and `selection` entries of `<side>_fresh.json`.
- All tables: `python scripts/diag/online_linear_summary.py` → `results/online_linear/summary.txt`.

## Addendum: the tracker in the coordinates of the one-direction diagonal

`python scripts/diag/online_linear.py --mode combo --side <side> --out results/online_linear/<side>_combo.json`,
table in `results/online_linear/combo_summary.txt` (R / u = above / below the side's paired 2 s.e.). The rule of
Section 4 without its own diagonal runs in the coordinates $D=D_{\text{raw}}\exp(\theta p)$, $p$ the centred
$\log h$ of polon's sketch pair at its refresh; when $\theta$ or $p$ changes the state is re-expressed
($U\leftarrow\operatorname{qr}(SU)$, $K$ and $\ell$ from the model covariance $S(\ell P+UKU^\top)S$), not re-seeded.

- **V1**, $\theta$ of `results/dmm_dirs` `d1_nm` (no `d1_nm_dep` pipeline exists in those files). Against polon it is
  above by .078 on `q_proj.B` at step 128, the step at which $\theta$ jumps from 0 to .97, and by .007 on
  `down_proj.A` at step 128. Against `d1_nm` at steps 250 and 300 it is within 2 s.e. or below on five sides and above
  by .018 on `q_proj.B` at step 250.
- **V2**, $\theta$ by a per-update Newton step of gain $\rho$ on $-N^2/Q$ from the current and the previous block
  with $Y$ fixed inside the derivative. It is never above polon by more than .005 and never above the plain rule.
  Against `d1_nm` it is above by more than 2 s.e. on `q_proj.B` at every step (.012–.044), on `q_proj.A` and
  `up_proj.B` at steps 128 and 200, and on `gate_proj.B` at 128 and 200; below on `down_proj.A` from step 250. Its
  $\theta$ at step 300 is −1.34 (`up_proj.B`, against −1.53), −.31, −.21, +.33, +.17, +.08; whether the smaller
  values are the gain or the fixed-$Y$ derivative was not separated.
- **V3**, level and one weight scale from the note's (6) on the same pair statistics. It differs from V2 by at most
  .005 on five sides and is above it by .006–.019 on `v_proj.B` (below that side's .030).

The combination does not dominate both parents on all six sides.
