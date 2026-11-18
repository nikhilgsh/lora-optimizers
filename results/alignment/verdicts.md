## Verdicts

**Takeaway.** The toy gets the ordering and the timing of the Nyström advantage right: Nyström beats PoLoRA, the lead peaks early, and most of it is gone by the end of the decay. It overstates the size of the lead by 5–100×. The main measured cause is gradient noise: per optimizer step, the toy is 3–45× more noise-dominated than the LLM (row 5). Use the toy for signs and orderings. Do not use its magnitudes or its batch-size trends for the LLM until it is recalibrated.

All toy numbers are excess loss (held-out KL). All LLM numbers are full held-out CE, which includes data entropy, and the LLM floor L* is not identified (row 11, preliminary). Rows that need a floor or an excess loss for the LLM (row 4b, row 9, the slope used in row 10) therefore compare different quantities. The verdicts below rest on the rows that are differences or ratios of LLM losses (rows 1, 2, 3, 5, 6, 7), where the unknown floor cancels.

1. **Does Nyström beat PoLoRA and DiMuon at tuned lr? (rows 1, 1n, 10, 8)**
   - *Licensed:* the sign against PoLoRA at both batches, and against DiMuon at B16.
   - *Not licensed:* any magnitude. The toy gap is 11× the LLM gap at B16 and ~100× at B128. As a fraction of the total loss decrease, it is 5× at B16 and 52× at B128.
   - *Not licensed:* the sign against DiMuon at B128. The toy has Nyström ahead (−0.0075); the LLM has it behind (+0.0013), at one seed, which is about 3× the PoLoRA seed σ of ~0.0004.
   - *Token budget (row 8):* in the toy the gap shrinks as tokens grow (B16 −0.025 → −0.010 → −0.002 at 1×/2×/4×). The toy therefore predicts that the LLM's 2× test would shrink the LLM gap further. The LLM side of this row is unmeasured.

2. **Does the mid-run lead decay away by the end of training? (row 2)**
   - *Licensed:* qualitatively yes. The survival ratio S = gap(T)/gap(mid) is below 1 in every cell of both systems.
   - *Aligned at B16:* at the Nyström lr*, S is 0.22 in the toy and 0.14 in the LLM, and within 2× at 1.8·lr*.
   - *Not aligned at B128:* the toy keeps 0.31 of the lead, the LLM keeps 0.03.
   - *B16-vs-B128 ordering is inverted:* toy S(B128) > S(B16), LLM S(B128) < S(B16).
   - *Faster refresh (row 2fr):* refreshing every 2.2% of T does not reproduce the LLM's near-zero B128 survival either (toy 0.15, LLM 0.017).
   - So conclusions about how batch size changes the decay are not licensed.

3. **How does the lr scale with batch? (row 3)**
   - *Licensed:* the exponent is sublinear, in 0.25–0.5 for every optimizer, within 2× in both systems.
   - *Not licensed:* the ordering across optimizers. The LLM has DiMuon (0.51) well above the polar optimizers (0.26–0.30). The toy has all three at 0.40–0.46.

4. **Step stability: critical sharpness c_crit (row 6)**
   - c_crit is the smallest multiple of the applied step at which the held-out loss rises.
   - *Licensed for Nyström:* 3 of 5 windows are within 2×, and c_crit is above 1 for most steps in both systems.
   - *Not licensed for DiMuon:* the toy's c_crit is ~3× the LLM's in all 5 windows. The LLM's DiMuon steps sit at or past the edge along their own direction (median 0.5–1.8); the toy's do not (1.6–4.1).
   - *Caveat:* part of this gap may come from the LLM's small held-out set (4 contexts). The toy's "hard" readout uses 8192 independent samples.

5. **Gradient noise (rows 5, 5b, 5c)**
   - *Ordering is licensed (row 5b):* B_noise is the batch size at which gradient noise equals signal, tr Σ/‖ḡ‖². Nyström's B_noise is about 2× PoLoRA's at the same step in both systems (toy 2.1–4.4, LLM 2.2).
   - *Level is not:* B/B_noise in the toy is 0.004× the LLM value at init and 0.02–0.3× after it. In other words, B16 in the toy is noisier than B16 in the LLM by 3–45× (Nyström 12–45×, PoLoRA 6×, DiMuon 3×).
   - *Units:* per supervised token, the LLM's B_noise (1.3e4–1e6 tokens) is 6–40× the toy's per-example value (2e3–3e4). That is far less than the 1470 labelled tokens one LLM "example" (a packed sequence) carries against the toy's one label. So the toy's per-step excess noise comes from its single-label examples, partly offset by noisier tokens in the LLM.
   - *Late LLM value may be low (row 5c):* the late train-tail value was measured on rows the run had partly seen (~28%). On never-trained eval documents, B_noise grows 177 ± 84× from base, against 76× on the train tail. The true late LLM B_noise may be up to ~2× higher, but the uncertainty is large.

6. **Centering (row 7)**
   - *Licensed:* the null result on final loss. Both systems are within seed noise (toy −0.0013/+0.0006, LLM +0.0002/+0.0003).
   - *Not measured in the LLM:* the toy's in-training descent ratio (1.02/1.00), so there is nothing to license.

7. **Loss-curve shape (row 4a)**
   - The toy is less front-loaded: it makes 17–31% of its total decrease in the second half, against 8–15% for the LLM, 2–3× more.
   - Toy conclusions about late-phase dynamics (decay-phase gains, survival) therefore get 2–3× more room in the toy than in the LLM.

**Cheapest calibration change.** Give each toy "sequence" m labelled examples, i.e. multiply the per-step batch by m at the same step count (`--Bs 16m --N 64000m`). The target is to close the 3–45× gap in B/B_noise after init (largest for Nyström) (row 5).

A one-seed pilot at m = 32 (rows C1, C2; B = 512 and B = 4096, T = 4000/500, lr bracketed at B512, 6 lrs) gave:
- the tuned Nyström−PoLoRA gap fell from −0.025 to −0.0008 at B16 (LLM −0.0022) and from −0.020 to −0.0006 at B128 (LLM −0.0002);
- S fell from 0.22 to 0.04 at B16 (LLM 0.14) and from 0.31 to 0.09 at B128 (LLM 0.03).

So m = 32 moves rows 1, 1n, 2 and 10 onto the LLM's scale, slightly overshooting at B16. The prediction is that it also moves row 4a toward the LLM (more front-loaded) and lowers DiMuon's c_crit toward the edge (row 6). It does not yet fix the inverted B16-vs-B128 ordering of S (toy 0.04 < 0.09, LLM 0.14 > 0.03).

These pilot readings are provisional: one seed, gaps of ~0.001, and the toy seed σ at m = 32 is unmeasured. The (a, β) map being built separately is the place to fix the remaining shape rows.
