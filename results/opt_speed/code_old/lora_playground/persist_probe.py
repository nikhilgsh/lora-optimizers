"""Kept-checkpoint fractions and the online step-Gram persistence probe.

`--checkpoint_keep_fracs f1,f2,...` keeps the full checkpoint at steps round(f * max_steps)
past rolling pruning and the clean-finish cleanup.

`--persist_probe_modules m1,m2,...` accumulates, for each named LoRA pair (A: (r, d_in),
B: (d_out, r)), in fp32 on the parameters' device, between consecutive kept checkpoints:

    G_A = Σ_t ΔA_tᵀ ΔA_t   (d_in × d_in)      G_B = Σ_t ΔB_t ΔB_tᵀ   (d_out × d_out)

with ΔA_t = A_t − A_{t−1} the applied optimizer step, plus the step count n. The window's
state is written as `persist_probe.pt` into every checkpoint dir (so a resume continues the
window); at a kept step the window is closed there and reset. Net displacement over a window
is A(kept_j) − A(kept_{j−1}) from the two kept checkpoints.
"""
from __future__ import annotations

import re
from pathlib import Path

import torch

PROBE_FILE = "persist_probe.pt"


def keep_frac_steps(spec: str, max_steps: int) -> list[int]:
    """Steps round(f * max_steps) for f in the comma list `spec` (each f in (0, 1]); [] if empty."""
    steps = set()
    for tok in str(spec or "").split(","):
        if not tok.strip():
            continue
        f = float(tok)
        if not 0.0 < f <= 1.0:
            raise ValueError(f"--checkpoint_keep_fracs entries must be in (0, 1]; got {f}")
        steps.add(max(1, int(round(f * max_steps))))
    return sorted(steps)


def _match(name: str, pattern: str) -> bool:
    # Dotted-boundary match: "layers.3.self_attn.q_proj" matches "...model.layers.3.self_attn.q_proj[default]"
    # but not "layers.13.self_attn.q_proj".
    return re.search(r"(^|\.)" + re.escape(pattern) + r"(\[|$)", name) is not None


class StepGramProbe:
    """Per-pair step Gram accumulators over a window of optimizer steps (see module doc)."""

    def __init__(self, named_pairs, patterns, *, start_step: int = 0):
        self.pairs = []  # (name, A, B)
        for pat in patterns:
            hits = [(n, A, B) for A, B, n in named_pairs if _match(n, pat)]
            if len(hits) != 1:
                raise ValueError(f"--persist_probe_modules pattern {pat!r} matched {len(hits)} LoRA pairs "
                                 f"({[h[0] for h in hits][:4]}); need exactly 1")
            self.pairs.append(hits[0])
        self._pre = None
        self.reset(start_step)

    def reset(self, start_step: int) -> None:
        self.window_start = int(start_step)
        self.n = 0
        self.G_A = {n: torch.zeros(A.shape[1], A.shape[1], dtype=torch.float32, device=A.device)
                    for n, A, _ in self.pairs}
        self.G_B = {n: torch.zeros(B.shape[0], B.shape[0], dtype=torch.float32, device=B.device)
                    for n, _, B in self.pairs}

    @torch.no_grad()
    def pre(self) -> None:
        self._pre = [(A.detach().float().clone(), B.detach().float().clone()) for _, A, B in self.pairs]

    @torch.no_grad()
    def post(self) -> None:
        for (n, A, B), (A0, B0) in zip(self.pairs, self._pre):
            dA = A.detach().float() - A0
            dB = B.detach().float() - B0
            self.G_A[n].addmm_(dA.T, dA)
            self.G_B[n].addmm_(dB, dB.T)
        self.n += 1
        self._pre = None

    def state(self, step: int, *, closed: bool) -> dict:
        return {"window_start": self.window_start, "window_end": int(step), "n_steps": self.n,
                "closed": bool(closed), "names": [n for n, _, _ in self.pairs],
                "G_A": {n: g.cpu() for n, g in self.G_A.items()},
                "G_B": {n: g.cpu() for n, g in self.G_B.items()}}

    def save(self, ckpt_dir, step: int, *, closed: bool) -> Path:
        path = Path(ckpt_dir) / PROBE_FILE
        tmp = path.with_suffix(".pt.tmp")
        torch.save(self.state(step, closed=closed), tmp)
        tmp.replace(path)
        return path

    def restore(self, ckpt_dir, step: int) -> str:
        """Continue the window saved in `ckpt_dir` (a resume). Returns what happened."""
        path = Path(ckpt_dir) / PROBE_FILE
        if not path.exists():
            self.reset(step)
            return "missing"
        st = torch.load(path, map_location="cpu")
        if st["closed"] or st["names"] != [n for n, _, _ in self.pairs]:
            self.reset(step)
            return "closed" if st["closed"] else "names_mismatch"
        self.window_start, self.n = int(st["window_start"]), int(st["n_steps"])
        for n, _, _ in self.pairs:
            self.G_A[n].copy_(st["G_A"][n])
            self.G_B[n].copy_(st["G_B"][n])
        return "continued"
