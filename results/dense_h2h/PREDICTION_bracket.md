# dense_h2h bracket: frozen prediction

Written before submission, from the step-875 evals of dense_h2h_fast (lr 0.2): c = 0.1125 / 0.45 / 1.8 give
0.3554 / 0.3596 / 0.3658. A quadratic in x = log4(c/0.45) through those three points,
y = 0.3596 + 0.0052·x + 0.0010·x², has its minimum at x ≈ −2.6 (c ≈ 0.012).

- E (c = 0.028125, x = −2), lr 0.2: predicted step-875 loss 0.3532, i.e. below B by about 2e-3, so θ is still
  unbracketed below. Kill (θ bracketed at c ≈ 0.11): E's final loss ≥ B@0.2's final loss.
- B at lr 0.14 / 0.28: predicted B's best lr is 0.14 or 0.2 (arm A prefers the low edge at step 875), with lr 0.28
  worse than lr 0.2 by ≥ 1e-3. Kill: B@0.28 < B@0.2.
- The quadratic is a three-point extrapolation off the grid edge; its minimum location is a guess, not a fit.
