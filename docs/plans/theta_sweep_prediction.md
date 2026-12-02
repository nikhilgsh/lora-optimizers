# θ sweep: frozen predictions

Status: pending ladder (results/theta_ladder_xf/).

This file will hold the θ model's predictions for the four damped-d-side runs of `results/theta_sweep/`
(`--damped_placement {raw, whitened} --damped_theta_rule fixed --damped_theta_value {3e-4, 3e-3}`, i.e. 3× and 30×
polon's floor δ = 1e-4 added on top of it), against the polon control `results/polon_seed1/ref.out`. The predictions are
committed before any of those runs reports a result.
