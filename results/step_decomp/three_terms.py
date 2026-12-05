"""Three-term split of the 40-step loss change of a continuation (results/step_decomp/<unit>.pt), no new passes.
Saved: M[s, t] = ⟨g(w_s), Δ_t⟩ (s = 0..40, t = 0..39), a_t = ⟨g(w̄), Δ_t⟩, L(w_s). Quadratic model along the window:
  K[s, t] = M[s+1, t] − M[s, t] ≈ Δ_sᵀ H Δ_t   (symmetrized)
Mean step Δ̄ = (1/40) Σ_t Δ_t (the "signal" step of the window), noise steps ξ_t = Δ_t − Δ̄. Then exactly (to 2nd order)
  Σ_t Δ_tᵀHΔ_t = 40 Δ̄ᵀHΔ̄ + Σ_t ξ_tᵀHξ_t.
Signal curvature: 40 Δ̄ᵀHΔ̄ = (1/40) Σ_{s,t} K[s,t] is biased up by the noise in Δ̄, so also the split-half form
  40 Δ̄₁ᵀHΔ̄₂ with Δ̄₁, Δ̄₂ the means of steps 0–19 and 20–39 (unbiased if the halves' noise is uncorrelated).
First order of the signal at w̄: Σ_t a_t = 40 ⟨g(w̄), Δ̄⟩.
Reported per unit: ΔL total, 40⟨g(w̄),Δ̄⟩, ½·signal curvature (plain and split-half), ½·noise curvature (= ½Σ diag K − ½·signal).
usage: python results/step_decomp/three_terms.py"""
import numpy as np, torch
for u in ("iter250", "iter250_l1"):
    r = torch.load(f"results/step_decomp/{u}.pt", weights_only=False)
    key = {(k, i): j for j, (k, i) in enumerate(zip(r["kind"], r["idx"]))}
    M = np.stack([r["gD"][key[("w", s)]].double().numpy() for s in range(41)])      # 41 x 40
    a = r["gD"][key[("wbar", -1)]].double().numpy()
    L = np.array([r["L"][key[("w", s)]] for s in range(41)])
    K = M[1:41] - M[0:40]; K = 0.5 * (K + K.T)
    n = 40
    tot_curv = np.trace(K)
    sig = K.sum() / n
    h1, h2 = slice(0, 20), slice(20, 40)
    sig_sh = n * (K[h1, h2].sum() / (20 * 20))
    first = a.sum()
    print(f"{u}: ΔL {L[40]-L[0]:+.3e} | first-order signal 40⟨g(w̄),Δ̄⟩ {first:+.3e} | ½ curvature: total {0.5*tot_curv:+.3e}, "
          f"signal {0.5*sig:+.3e} (split-half {0.5*sig_sh:+.3e}), noise {0.5*(tot_curv-sig):+.3e} (with split-half signal {0.5*(tot_curv-sig_sh):+.3e})")
