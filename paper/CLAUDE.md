# paper/ conventions (proposed new file: lora/paper/CLAUDE.md)

Manuscript: `paper/manuscript/` (`main.tex`). Build with the global LaTeX recipe from `paper/manuscript/` (`module load texlive/20240312 && latexmk -pdf -interaction=nonstopmode main.tex`; the pinned module has `libertinus`). Figure PDFs under `figs/` are tracked; `main.pdf` and build artifacts are gitignored.

## Prose (`paper/manuscript/`)

- **LaTeX accent consistency.** Lowercase variables/functions: `\tilde`, `\bar`, `\hat` (`\tilde{g}`, `\bar{m}`, `\hat{q}`); uppercase: `\widetilde{}`, `\overline{}`, `\widehat{}` (`\widetilde{G}`, `\overline{\Sigma}`, `\widehat{M}_A`). Subscripts outside: `\widetilde{G}_A` not `\widetilde{G_A}`.
- **No undefined jargon nouns in paper/notes prose — name the symbol or the plain object.** Banned bare: **"core"** ($C_A$, $C_B$, "the $r\times r$ matrices", "the partner-Gram update"), "the bulk", "the head/tail", "mass", "scope", **"partner factor"** ("$B$ (resp.\ $A$)"), **"gauge"** ("the rescaling $(A,B)\mapsto(cA,c^{-1}B)$"; "gauge-invariant" only with that definition inline). **"cell"/"cells"** banned in manuscript prose ("setting"); fine in code, `~/lora` notes, chat.
- **Paper LaTeX: spectral/operator norm is `\norm{X}_2`, never `\sigma_max(X)`/`\smax(X)`.** `\DeclarePairedDelimiter{\norm}{\lVert}{\rVert}` (`\norm{A}_2`, `\norm{B\dot A+\dot B A}_2`); `\smax` **only** for the appendix estimator; anchor `\norm{M}_2=\smax(M)`. **In prose call it the "spectral norm", not the "operator norm"**.
- **Magnitude wording (paper).** The factor step is *set*/*rescaled* to spectral norm $\rho$; the merged update is *bounded* by $\eta$ (`eq:ours-prodcap`). No "pin"/"re-pin", "radius", "cap".
- **Never frame \methodname{}/the method as "building on", "extending", or "improving" Product Muon (paper).** Product Muon is a *special case* ($P=I$, $Q=I$ AND magnitude control removed, `app:memoryless`); iMuon, LoRA-Muon are baselines. Shared ONLY: the product-linearized LMO scaffold (`eq:DeltaW-lin` + subadditive split); then state how \methodname{} *differs* (curvature-metric direction from per-sample loss control; separate magnitude rule). Product Muon is the foil, never the foundation.
- **No evocative experiment-setting labels in paper prose — name the actual config.** Banned: **"production setting"**, **"hero"** (any reader-facing use; the `fig:hero` label is fine), "showcase", "the X arm", "production batch". Write "Llama-3.2-1B on math at $r=256$" or cite the figure.
- **No disclaimers of claims never made (paper).** (/writing §3).

## Overleaf sync (`./paper/sync.sh`)

Syncs `paper/manuscript/` with the `overleaf` remote (`https://git.overleaf.com/<id>`) via `git commit-tree`/`git merge-tree`, **not** `git subtree`; `git push origin` does **NOT** update Overleaf.
- **Commit manuscript edits first** — `./paper/sync.sh push` ships `HEAD:paper/manuscript`. Then `git push origin main`, or **`./paper/sync.sh publish`** (refuses if `paper/manuscript/` is dirty or Overleaf advanced).
- `push` refuses if `refs/sync/overleaf-main` ≠ `overleaf/main`: run **`./paper/sync.sh pull`**, which 3-way merges and **overwrites the working `paper/manuscript/` tree** (no `MERGE_HEAD`; conflict markers only). **Commit any local working-tree edits first** (they are destroyed, not stashed); after, you **must** `git add paper/manuscript && git commit`, or the next push reverts Overleaf.
- **Git-bridge-outage fallback — the `lora-paper` GitHub mirror.** (`overleaf-github` remote): pull and **To _push_ during an outage, ship through the mirror in reverse**, per `docs/paper_sync.md`. The **live** project updates only via the Overleaf UI GitHub pull. **Do NOT advance `refs/sync/overleaf-main`** to a mirror commit.
