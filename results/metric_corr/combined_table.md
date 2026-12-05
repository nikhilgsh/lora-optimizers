| # | metric (better) | runs | width | 100–1000: cand-traj | 100–1000: Φ-traj | 500–1000: cand-traj | 500–1000: Φ-traj | verdict 100–1000 / 500–1000 |
|---|---|---|---|---|---|---|---|---|
| 1 | heldout_phi_profiled (lower) | xs_* | 512 | -8.1e-04 ± 1e-02 (0.49/0.51) | +9.4e-04 ± 1e-02 (0.45/0.55) | +2.1e-02 ± 2e-03 (0.41/0.59) | +2.1e-02 ± 1e-03 (0.36/0.64) | unresolved / disagrees |
| 2 | heldout_phi_profiled (lower) | xs_* | 2048 | +1.1e-01 ± 4e-02 (0.15/0.85) | +1.1e-01 ± 4e-02 (0.15/0.85) | +5.1e-02 ± 8e-04 (0.08/0.92) | +5.4e-02 ± 1e-03 (0.08/0.92) | disagrees / disagrees |
| 3 | heldout_phi_profiled (lower) | xs_* | 8192 | +2.3e-02 ± 7e-03 (0.26/0.74) | +2.5e-02 ± 8e-03 (0.25/0.75) | +2.4e-02 ± 9e-04 (0.03/0.97) | +2.4e-02 ± 7e-04 (0.02/0.98) | disagrees / disagrees |
| 4 | heldout_phi_profiled (lower) | xs_* | all | +7.2e-02 ± 2e-02 (0.22/0.78) | +7.8e-02 ± 2e-02 (0.21/0.79) | +4.1e-02 ± 8e-04 (0.12/0.88) | +4.3e-02 ± 5e-04 (0.11/0.89) | disagrees / disagrees |
| 5 | descent_cos (higher) | xd_* | 512 | -1.6e-04 ± 7e-05 (0.28/0.72) | -1.2e-04 ± 4e-05 (0.30/0.70) | -2.5e-05 ± 1e-05 (0.40/0.60) | -2.2e-05 ± 1e-05 (0.42/0.58) | disagrees / unresolved |
| 6 | descent_cos (higher) | xd_* | 2048 | -2.3e-04 ± 1e-04 (0.31/0.69) | -1.3e-04 ± 4e-05 (0.37/0.63) | -3.5e-05 ± 8e-06 (0.47/0.53) | -4.5e-05 ± 1e-05 (0.51/0.49) | unresolved / disagrees |
| 7 | descent_cos (higher) | xd_* | 8192 | -8.6e-05 ± 8e-05 (0.63/0.37) | +3.6e-06 ± 2e-05 (0.72/0.28) | +2.2e-05 ± 1e-06 (0.93/0.07) | +3.1e-05 ± 1e-06 (0.95/0.05) | unresolved / agrees |
| 8 | descent_cos (higher) | xd_* | all | -1.9e-04 ± 1e-04 (0.38/0.62) | -9.8e-05 ± 4e-05 (0.43/0.57) | -2.1e-05 ± 7e-06 (0.56/0.44) | -2.5e-05 ± 8e-06 (0.59/0.41) | unresolved / disagrees (mean; majority opposite) |
| 9 | dense_cos (higher) | dc_* | 512 | +2.1e-03 ± 6e-03 (0.53/0.47) | +1.5e-03 ± 6e-03 (0.50/0.50) | -7.8e-03 ± 7e-04 (0.41/0.59) | -8.1e-03 ± 5e-04 (0.37/0.63) | unresolved / disagrees |
| 10 | dense_cos (higher) | dc_* | 2048 | +4.5e-02 ± 4e-03 (0.31/0.69) | +4.6e-02 ± 4e-03 (0.31/0.69) | +4.5e-02 ± 5e-03 (0.24/0.76) | +4.6e-02 ± 5e-03 (0.23/0.77) | agrees (mean; majority opposite) / agrees (mean; majority opposite) |
| 11 | dense_cos (higher) | dc_* | 8192 | +4.5e-03 ± 5e-03 (0.29/0.71) | -2.4e-03 ± 6e-03 (0.25/0.75) | -5.0e-03 ± 1e-03 (0.08/0.92) | -1.2e-02 ± 4e-04 (0.03/0.97) | unresolved / disagrees |
| 12 | dense_cos (higher) | dc_* | all | +3.0e-02 ± 3e-03 (0.34/0.66) | +2.9e-02 ± 3e-03 (0.33/0.67) | +2.6e-02 ± 4e-03 (0.23/0.77) | +2.6e-02 ± 3e-03 (0.21/0.79) | agrees (mean; majority opposite) / agrees (mean; majority opposite) |
| 13 | dense_cosT (higher) | dc_* | 512 | -6.4e-03 ± 1e-03 (0.38/0.62) | -6.5e-03 ± 9e-04 (0.37/0.63) | -7.9e-03 ± 5e-04 (0.33/0.67) | -7.7e-03 ± 5e-04 (0.32/0.68) | disagrees / disagrees |
| 14 | dense_cosT (higher) | dc_* | 2048 | -1.5e-02 ± 4e-03 (0.18/0.82) | -1.3e-02 ± 4e-03 (0.19/0.81) | -9.7e-03 ± 4e-04 (0.15/0.85) | -1.0e-02 ± 2e-04 (0.15/0.85) | disagrees / disagrees |
| 15 | dense_cosT (higher) | dc_* | 8192 | +5.4e-03 ± 5e-04 (0.70/0.30) | +5.5e-03 ± 6e-04 (0.73/0.27) | +4.6e-03 ± 2e-04 (0.68/0.32) | +4.3e-03 ± 2e-04 (0.70/0.30) | agrees / agrees |
| 16 | dense_cosT (higher) | dc_* | all | -9.1e-03 ± 2e-03 (0.32/0.68) | -8.0e-03 ± 3e-03 (0.33/0.67) | -6.4e-03 ± 3e-04 (0.29/0.71) | -6.7e-03 ± 2e-04 (0.29/0.71) | disagrees / disagrees |
