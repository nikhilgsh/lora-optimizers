# Paper terminology (PoLoRA manuscript)

Moved verbatim from the Claude memory file `project_paper_terminology.md`.

Terminology locked for `paper/manuscript/` (grounded in a literature check over `docs/papers/`: GaLore, Spectron, LoRA-Muon, iMuon, Mousse, LoRA-RITE, SOAP). The norm, Product-Muon-framing and "hero"/"core" rules are in the repo CLAUDE.md and not repeated here.

- **The full weight is "weight matrix" (bare).** NOT "dense weight" (dense-vs-sparse is a contrast the paper never makes) and NOT "full weight"/"full-rank weight". "full-rank" is *inaccurate*: the derived update $\Delta W=-\tau P^{-1/2}\msign(P^{-1/2}GQ^{-1/2})Q^{-1/2}$ has rank $=\mathrm{rank}(G)\le$ batch/token count (rank-1 at batch 1). The full-vs-low-rank contrast is carried by "we now adapt it to LoRA". Literature: "weight matrix" dominant; "full weight" used by nobody. Refinement (2026-07-16, user-ratified): "full weight (matrix)" IS fine where the sentence explicitly contrasts with the LoRA product (e.g. "carries this update from the full weight matrix to the LoRA product", the Mousse/related-work sentences); the ban holds for generic references to $W$ and for "full-rank" describing updates.
- **Base layer in the FLOP appendix is "linear layer"**, not "dense layer".
- **$\rho=\eta/(\norm{A}_2+\norm{B}_2)$ is "update size $\rho$", NOT "step size"**: "step size" collides with the learning rate $\eta$; the user chose "update size" ("update size" appears in no paper, but is clearer).
- **No excessive possessives.** Recast clusters like "PoLoRA's/Adam's/Mousse's X" so the object is the subject or via "of"; 1–2 per paragraph is fine (codified in the `/writing` possessive rule).
- **Trace renders as "Tr"** (user, 2026-07-14): `\DeclareMathOperator{\Tr}{Tr}` in `main.tex` and the appendix-candidate standalones; if lowercase "tr" shows up, check the preamble declaration, not the body.
- **"factors" means the LoRA factors $A,B$ only, never $P,Q$.** $P,Q$ are "the preconditioners" (or "diagonal matrices" in a Kronecker-product sentence); "diagonal factors"/"Kronecker factors" for $P,Q$ is banned (user, 2026-07-16).
- **"precondition", NOT "whiten"** (came up multiple times). Title "Preconditioned Orthogonalized LoRA", lemma "Preconditioned spectral-norm LMO", ablation "curvature preconditioning". Describe our step AND baselines (Mousse etc.) as "preconditions the gradient by $H^{-1/2}$". "whiten" survives only in the label name `lem:whitened-spectral-lmo`.
- **A matrix is never "bounded"; its spectral norm is** (user, 2026-07-17, repeated slip). Write "the spectral norm of the merged update is bounded by $\eta$" (or $\norm{\Delta W}_2\le\eta$). The magnitude rule *sets/controls* sizes; the bound is the consequence the chosen sizes obey.
- **The merged-update bound is NOT a PoLoRA differentiator; Product Muon has it too** ("like Product Muon, we ensure that the linearized merged update has spectral norm bounded by $\eta$"). The differentiator is controlling the *factor* update sizes ($\norm{\Delta A}_2=\norm{\Delta B}_2=\rho$), which Product Muon leaves free; lead with factor control in abstract/intro/ablation prose.
- **Citing a paper directly → its own terminology is allowed** (user, 2026-07-16), even if on the banned-jargon list (LoRA-RITE's "escaped mass"; Compositional Muon's "gauge correction", re-ratified 2026-07-17). The ban is on adopting such terms as OUR unattributed vocabulary; verify the term appears in the cited paper first.

**Why:** each item is a user correction or ratified decision; re-litigating or slipping costs a review round.

**How to apply:** check every manuscript proposal against this list and the repo CLAUDE.md "Response style" paper rules. See [[feedback-approve-edits-before-applying]].
