# When the product-aware $r\times r$ whitener can be replaced

Status: the condition in §2 is exact and checked numerically. The measurements in §3 are on a product-aware trajectory only. How much loss a given violation of the condition costs is not derived; §4 lists the paired runs that bear on it.

## 1. Setting

- Factors $A$ ($r \times d_{\rm in}$) and $B$ ($d_{\rm out} \times r$); merged weight change $BA$.
- $P$ ($d_{\rm out}$) and $Q$ ($d_{\rm in}$): positive diagonal curvature factors.
- $M_A$ ($r \times d_{\rm in}$): momentum of the gradient with respect to $A$. $X = M_A Q^{-1/2}$, assumed of full row rank $r$, and $S = XX^\top$.
- $\operatorname{msign}(Y) = (YY^\top)^{-1/2} Y$, the orthogonal polar factor of a full-row-rank $Y$.
- A method is specified by a symmetric positive definite $r\times r$ matrix $K$, its whitener for the step in $A$:

$$D_A(K) = K^{-1/2}\operatorname{msign}\!\bigl(K^{-1/2}X\bigr)\,Q^{-1/2}, \qquad \text{contribution to the merged step: } B\,D_A(K), \text{ rescaled to a prescribed size.} \tag{1}$$

| method | $K$ |
|---|---|
| product-aware (PoLoRA) | $C_B = B^\top P B$ |
| one-sided | $I_r$ |
| factorwise | a running average of $G_A Q^{-1} G_A^\top$, with $G_A$ the gradient with respect to $A$ |
| Dimuon | diagonal, from the row energies of the stored momentum of $A$ (`lora_playground/third_party/dimuon.py`, `_conditioner`) |

The step in $B$ is the mirror image, with $C_A = AQA^\top$ in place of $C_B$.

## 2. Exact statements

**(a) The $r\times r$ part of the step is a geometric mean.** With $M_1 \,\#\, M_2 = M_1^{1/2}\bigl(M_1^{-1/2} M_2 M_1^{-1/2}\bigr)^{1/2} M_1^{1/2}$ the geometric mean of two positive definite matrices,

$$K^{-1/2}\operatorname{msign}\!\bigl(K^{-1/2}X\bigr) = \bigl(K^{-1} \,\#\, S^{-1}\bigr)\,X. \tag{2}$$

Proof: $\operatorname{msign}(K^{-1/2}X) = (K^{-1/2} S K^{-1/2})^{-1/2} K^{-1/2} X$, and $K^{-1/2}(K^{-1/2} S K^{-1/2})^{-1/2}K^{-1/2}$ is $K^{-1}\,\#\,S^{-1}$ by definition.

**(b) Product-aware is invariant.** $B\,C_B^{-1/2} = P^{-1/2}U$ with $U = P^{1/2} B\, C_B^{-1/2}$, and $U^\top U = I_r$. So $B\,D_A(C_B)$ depends on $B$ only through the column space of $P^{1/2}B$. Under $(A, B) \mapsto (RA, BR^{-1})$ with $R$ invertible, for which $M_A \mapsto R^{-\top}M_A$, the contribution $B\,D_A(C_B)$ is unchanged.

**(c) Equivalence condition.** For a fixed $B$, $P$, $Q$ and full-row-rank $X$, a method with whitener $K$ gives the same contribution $B\,D_A(K)$ as the product-aware method, up to the overall size that the rescaling fixes, if and only if

$$K \propto C_B, \qquad\text{equivalently}\qquad K^{-1/2}\, C_B\, K^{-1/2} \propto I_r. \tag{3}$$

Proof: by (2) and injectivity of $B$ and of right-multiplication by $X$, equality up to a scalar $c$ means $K^{-1}\,\#\,S^{-1} = c\; C_B^{-1}\,\#\,S^{-1}$. The geometric mean determines its first argument ($M_1 \# M_2 = G$ gives $M_1 = G M_2^{-1} G$), so $K^{-1} = c^2 C_B^{-1}$.

**(d) Mismatch.** Define the mismatch of a method at a point of a trajectory as

$$\kappa_A = \sqrt{\lambda_{\max}/\lambda_{\min}}\ \text{ of }\ K^{-1/2} C_B K^{-1/2}, \tag{4}$$

and $\kappa_B$ likewise with $C_A$. $\kappa_A = 1$ is condition (3). When $K$, $C_B$ and $S$ commute, $\kappa_A$ is the largest ratio by which the two methods' steps differ between directions of the $r$-dimensional space.

**Consequence.** Replacing the product-aware whitener by $K$ changes nothing along a trajectory on which $\kappa_A = \kappa_B = 1$. For the one-sided method this reads: the columns of $P^{1/2}B$ are orthonormal up to a common scale, and so are the rows of $AQ^{1/2}$. Whether a mismatch above 1 costs loss is not determined by these statements.

Numerical check of (2), (b), (3) on random matrices ($r = 6$, float64): residuals below $10^{-14}$; $K = I$ with mismatch 2.2 changes the normalised contribution by 0.25 in Frobenius norm.

## 3. Measured mismatch of the one-sided whitener on a product-aware trajectory

Llama-3.2-1B, OpenMathInstruct-2, kl-diag PoLoRA with a prescribed cosine step size (`params/e3_prescribedS_cosine_kldiag_llama32_openmath_r16r256.json`), one checkpoint per rank; `scripts/analysis/whitener_spread.py`, output `results/whitener_spread/`. With $K = I$ the mismatch (4) is the spread of $C_B$ or $C_A$. Medians over the 112 adapted matrices:

| | r16, step 6000 | r256, step 5250 |
|---|---|---|
| $\kappa_A$ (from $C_B$) | 1.8 | 8.4 |
| $\kappa_B$ (from $C_A$) | 1.8 | 7.7 |
| the same from the 90th and 10th percentile eigenvalues of $C_B$ | 1.5 | 2.9 |
| $\kappa_A$ with $P = I$ (from $B^\top B$) | 1.9 | 9.5 |

Condition (3) fails for the one-sided whitener on this trajectory, more strongly at r256.

Limits:

- The trajectory is the product-aware one. Condition (3) for another method has to be evaluated on that method's own trajectory; no such measurement exists for the one-sided, factorwise or Dimuon whiteners.
- One checkpoint per rank, mid-run, one seed.
- Pairs are matched to adapter tensors by module definition order with shapes asserted, which cannot distinguish modules of equal shape within a layer.

## 4. Paired losses already on disk

Final eval loss at each variant's best learning rate, constant learning rate, from the per-setting tables of `docs/notes/leaderboard.md` (generated by `scripts/analysis/build_leaderboard_doc.py`). Seed spread $\sigma = 0.0017$ (AdamW multiseed, OLMo-2-1B, nearest anchor).

| setting | product-aware | factorwise | one-sided |
|---|---|---|---|
| Qwen2.5-1.5B, code, r256 | 0.5988 | 0.5992 | 0.6003 |
| Qwen2.5-1.5B, math, r256 | 0.2877 | 0.2867 | 0.2882 |
| Llama-3.2-1B, code, r256 | 0.6848 | 0.6867 | 0.6874 |
| Llama-3.2-1B, math, r16 | 0.4152 | 0.4187 | 0.4158 |
| Llama-3.2-1B, math, r64 | 0.3853 | 0.3900 | 0.3886 |
| Llama-3.2-1B, math, r256 | 0.3650 | — | 0.3673 |

One seed; learning-rate grids spaced by a factor 3.

## 5. Not established

- The loss cost of a given mismatch.
- The mismatch of Dimuon's whitener on Dimuon's trajectory.
- Whether the differences in §4 persist under a decaying learning-rate schedule: no factorwise or one-sided run with a cosine schedule exists.
- Rebalancing a product-aware run (`e2_rebalance_kldiag_llama32_openmath_r256_h100`: 0.3644 without, 0.3648 with) does not bear on the value of invariance. By (b) the rebalancing leaves the product-aware step unchanged, so the agreement confirms (b) numerically and nothing more.
