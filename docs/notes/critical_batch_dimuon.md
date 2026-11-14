# Critical batch size of DiMuon across rank, and DiMuon with whitening

Llama-3.2-1B on OpenMathInstruct-2, one seed. The question is whether the critical batch size depends on the LoRA rank, and whether it moves with $r_{\rm eff}$, the stable rank $\|\Delta w\|_F^2/\|\Delta w\|_2^2$ of the merged step (median over matrices).

The link to the rank dependence of the best step size is through the gradient signal-to-noise ratio, $\mathrm{SNR}_W = n/B_{\rm simple}$ for a batch of $n$ sequences, with $B_{\rm simple}$ the simple noise scale of McCandlish et al. (arXiv 1812.06162), so a weakly rank-dependent $\mathrm{SNR}_W$ (`sstar_rank_invariance.md` §8) predicts a critical batch that depends little on rank.

## Protocol

We use branched training (Merrill et al., arXiv 2505.23971), in two stages:
- a base run of 1000 steps at 16 sequences per batch and a constant learning rate,
- then branches from its step-1000 checkpoint at batch $16k$ sequences, each for 6400 sequences.

In every branch the learning rate is tuned over the base value times $k^{p}$, so a mis-set learning rate cannot pass for a batch effect. $\Delta$ is the best eval loss of a branch minus that at $k = 1$, and the critical batch is the largest batch with $\Delta$ below 0.005.

## Results

| batch (sequences) | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| DiMuon, r16, $\Delta$ | 0 | +0.0043* | +0.0007* | +0.0021 | +0.0074 |
| DiMuon, r256, $\Delta$ | 0 | $-0.0000$* | +0.0002 | +0.0016 | +0.0059 |
| DiMuon with whitening, r256, $\Delta$ | 0 | +0.0002 | +0.0006 | +0.0012 | +0.0034 |

(* best learning rate at the edge of the grid.)

- The critical batch of DiMuon is about 128 sequences at both ranks.
- $r_{\rm eff}$ nonetheless differs tenfold between the ranks, 14 against 139.
- The best learning rate grows as about $k^{0.5}$ at r16 and $k^{0.25}$ at r256, one grid step apart at $k = 16$.
- An earlier run at one untuned learning rate for both ranks showed a smaller critical batch at r256, an artefact of a learning rate above the r256 optimum.
- DiMuon with whitening multiplies each factor's DiMuon direction by the inverse square root of the other factor's Gram matrix, computed by a two-step Newton–Schulz iteration.
- It scales the two terms of the merged step to equal norm, with the learning rate setting the Frobenius norm of the merged step.
- With the learning rate bracketed it reaches a lower best eval loss than DiMuon at $k = 1$ (table below) and loses less at the largest batch (table above).
- Its lead over DiMuon is flat at all smaller batches, so its larger critical batch rests on the largest batch alone, a gap of about $1.4\sigma$ with $\sigma = 0.0017$ the AdamW seed spread.
- Its $r_{\rm eff}$ at the same merged step size is compared with that of DiMuon in the table below, so the larger critical batch does not follow from $r_{\rm eff}$.

| | DiMuon with whitening | DiMuon |
|---|---|---|
| best eval loss at $k = 1$ | 0.4317 | 0.4383 |
| $r_{\rm eff}$ at r16 | 15.0 | 12.2 |
| $r_{\rm eff}$ at r64 | 53.6 | 46.3 |
| $r_{\rm eff}$ at r256 | 148 | 138 |
| rank exponent of $r_{\rm eff}$ | 0.82 | 0.88 |

## Limits

- Short runs (1000 steps plus a 400-step branch) at a constant learning rate, which flatters some optimizers.
- Under linear decay to zero over 9000 steps, with the learning rate bracketed for each optimizer, DiMuon with whitening loses the lead it holds early in training:

  | optimizer | best learning rate | final eval loss |
  |---|---|---|
  | DiMuon with whitening | 5.5e-2 | 0.3485 |
  | DiMuon | 3e-3 | 0.3475 |
  | PoLoRA | 5.5e-2 | 0.3477 |

- In the branched runs most of its lead was already present at the base checkpoint, and the best branch learning rate is well below the base value for both optimizers, so each branch acts as a short learning-rate decay and cannot separate removing the loss added by gradient noise from faster progress.

## Sources

| item | data | how to reproduce |
|---|---|---|
| DiMuon critical batch | `results/cbs2_dimuon/br_r{16,256}_lr*_k*_m*.log`, bases `base_r{16,256}_lr*.log` | `~/.tmp_scripts/cbs2_worker.sh` |
| DiMuon with whitening, critical batch | `results/cbsw_dimuon_white/br_r256_*.log`, base `base_r256_lr1.5e-2.log` | `lora_playground/dimuon_white.py` (`--optimizer dimuon-white-lora`), `~/.tmp_scripts/cbsw_worker.sh` |
| linear decay, 9000 steps | `logs/lin0_dimuon{,_white}_llama32_openmath_r256{,_br}` | `params/lin0_dimuon{,_white}_llama32_openmath_r256{,_br}.json`, `scripts/sweep/sweep_dimuon_generic.sh` |
| $r_{\rm eff}$ | `results/assumption_tests/{dimuon_srank,dimuon_white_srank}/r{16,64,256}.log` (event `merged_spectrum`) | `train_lora.py --merged_step_spectrum` |
