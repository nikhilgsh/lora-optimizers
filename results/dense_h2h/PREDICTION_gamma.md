# dense per-side θ = γ·τ̄ (γ = d/n_eff): frozen prediction

Written before submission. θ = tr(Td)/n_eff, n_eff = 199 · 121 = 24079 (EMA weights (1+β)/(1−β) at β = 0.99 times the
measured median effective rows per step, results/theta_rmt from a B16 polon checkpoint), so θ/τ̄ = d/n_eff:
0.021 (d=512), 0.085 (d=2048), 0.34 (d=8192). Comparand: constant θ = 0.1125·τ̄ at lr 0.2, final 0.34310 (same protocol);
loss is flat within 2.3e-4 for constant c ∈ [0.028, 0.1125] at lr 0.2.

- Prediction: final within 3e-4 of 0.34310 (per-side variation within this range does not matter), most likely slightly
  above because d=8192 sides get 3× more damping than c=0.1125 and over-damping costs (c=0.45: +1.0e-3 at lr 0.2).
- Kill of "γ is no worse than the best constant": final > 0.34360 (≥ 5e-4 above).
- Support for "γ beats the best constant": final < 0.34280.
