"""Per-step projection of the optimizer-consumed factor gradients onto a FIXED basis (--grad_proj_dump).

For each listed side (module, A|B) with rows oriented as the optimizer reads them (A side: G = A.grad, r x d_in;
B side: G = B.grad^T, r x d_out) and a fixed orthonormal basis Q (d x m, fp32, from --grad_proj_basis), every
dumped step stores

    P_t    = G_t Q                         (r x m)
    g_sq_t = ||G_t||_F^2
    p_sq_t = ||P_t||_F^2,  resid_sq_t = g_sq_t - p_sq_t = ||G_t - G_t Q Q^T||_F^2  (Q orthonormal)

where G_t is the gradient optimizer.step() consumes: the summed microbatch gradient after the global-norm clip,
before momentum. In the fused-clip path (stacked state) p.grad is unclipped and the optimizer multiplies by
`grad_scale_buf` where it reads it; the same factor is applied here. The clip coefficient c_t and the pre-clip global
norm are stored per step, so the raw (unclipped) projection is P_t / c_t.

Storage: a GPU ring of `flush_every` steps per side (no host sync per step); a flush writes one file
<dir>/gproj_s<first>_e<last>.pt. P is stored as fp16 with a per-(step, column) fp32 scale
(P = proj.float() * col_scale[..., None, :]) so low-curvature columns, whose entries can sit below fp16's normal
range, keep fp16's relative precision. `load_grad_proj(dir)` concatenates the files and keeps one row per step
(the newest file wins), so a resume that re-runs steps after the last checkpoint stays consistent.

Basis file (scripts/diag/make_grad_proj_basis.py): torch dict with
    "bases":   {"<module>:<side>": Q (d x m fp32)}          module as in "model.layers.3.self_attn.q_proj"
    "rayleigh":{"<module>:<side>": q_j^T F q_j (m,)}        Fisher eigenvalues on the eigenvector columns
    "eigvals": {"<module>:<side>": full Fisher spectrum, descending}
    "n_top":   {"<module>:<side>": number of leading eigenvector columns}
"""
from __future__ import annotations

import glob
import json
import os
import re

import torch


def _module_of(pair_name: str) -> str:
    """PEFT pair name ("base_model.model.model.layers.3.self_attn.q_proj[default]") without the adapter suffix."""
    return re.sub(r"\[[^\]]*\]$", "", pair_name)


def match_basis_keys(keys, named_pairs):
    """{basis key: (param, side)}: each "<module>:<side>" key must match exactly one named pair whose module path
    equals or ends with "." + <module>."""
    out = {}
    for key in keys:
        mod, side = key.rsplit(":", 1)
        if side not in ("A", "B"):
            raise ValueError(f"grad_proj basis key {key!r}: side must be A or B")
        hits = [(A, B) for A, B, n in named_pairs
                if _module_of(n) == mod or _module_of(n).endswith("." + mod)]
        if len(hits) != 1:
            raise ValueError(f"grad_proj basis key {key!r} matches {len(hits)} LoRA pairs (need exactly 1)")
        A, B = hits[0]
        out[key] = (A, side) if side == "A" else (B, side)
    return out


def load_basis(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if "bases" not in obj:
        raise ValueError(f"{path}: not a grad_proj basis file (no 'bases')")
    return obj


class GradProjDumper:
    """Buffers P_t = G_t Q per listed side on the parameters' device and flushes every `flush_every` steps."""

    def __init__(self, named_pairs, basis_path, out_dir, every=1, flush_every=100):
        if every < 1 or flush_every < 1:
            raise ValueError("grad_proj every / flush_every must be >= 1")
        self.out_dir, self.every, self.flush_every = out_dir, int(every), int(flush_every)
        self.basis_path = os.path.abspath(basis_path)
        basis = load_basis(basis_path)
        self.keys = sorted(basis["bases"])
        self.targets = match_basis_keys(self.keys, named_pairs)
        self.Q, self.buf, self.meta_sides = {}, {}, {}
        for key in self.keys:
            p, side = self.targets[key]
            r, d = (p.shape[0], p.shape[1]) if side == "A" else (p.shape[1], p.shape[0])
            Q = basis["bases"][key]
            if Q.ndim != 2 or Q.shape[0] != d:
                raise ValueError(f"grad_proj basis {key}: Q has shape {tuple(Q.shape)}, need ({d}, m) for this side")
            Q = Q.to(device=p.device, dtype=torch.float32).contiguous()
            m = Q.shape[1]
            self.Q[key] = Q
            self.buf[key] = {
                "proj": torch.empty(self.flush_every, r, m, dtype=torch.float16, device=p.device),
                "col_scale": torch.empty(self.flush_every, m, dtype=torch.float32, device=p.device),
                "g_sq": torch.empty(self.flush_every, dtype=torch.float32, device=p.device),
                "p_sq": torch.empty(self.flush_every, dtype=torch.float32, device=p.device),
            }
            self.meta_sides[key] = {"r": r, "d": d, "m": m,
                                    "n_top": int(basis.get("n_top", {}).get(key, m))}
        self.steps, self.clip_coef, self.grad_l2 = [], [], []
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump({"basis": self.basis_path, "every": self.every, "flush_every": self.flush_every,
                       "sides": self.meta_sides,
                       "layout": "P = proj.float() * col_scale[:, None, :]; rows r of G (A: A.grad, B: B.grad^T); "
                                 "G = consumed (post-clip) gradient; raw = P / clip_coef"}, f, indent=1)

    def due(self, step):
        return step % self.every == 0

    def gradient(self, key, grad_scale=None):
        """The rows-oriented fp32 gradient of `key` exactly as the optimizer consumes it."""
        p, side = self.targets[key]
        G = p.grad.float()
        if side == "B":
            G = G.t()
        if grad_scale is not None:
            G = G * grad_scale
        return G

    @torch.no_grad()
    def record(self, step, clip_coef=1.0, grad_l2=float("nan"), grad_scale=None):
        """Called right before optimizer.step(). grad_scale: the fused-clip tensor the optimizer multiplies into
        p.grad where it reads it (None when p.grad already holds the consumed gradient)."""
        i = len(self.steps)
        for key in self.keys:
            G = self.gradient(key, grad_scale)
            P = G @ self.Q[key]
            b = self.buf[key]
            s = P.abs().amax(dim=0).clamp_min(1e-30)
            b["proj"][i].copy_(P / s)
            b["col_scale"][i].copy_(s)
            b["g_sq"][i].copy_(G.square().sum())
            b["p_sq"][i].copy_(P.square().sum())
        self.steps.append(int(step))
        self.clip_coef.append(float(clip_coef))
        self.grad_l2.append(float(grad_l2))
        if len(self.steps) == self.flush_every:
            self.flush()

    def flush(self):
        n = len(self.steps)
        if n == 0:
            return None
        out = {"steps": torch.tensor(self.steps, dtype=torch.long),
               "clip_coef": torch.tensor(self.clip_coef, dtype=torch.float32),
               "grad_l2": torch.tensor(self.grad_l2, dtype=torch.float32),
               "proj": {}, "col_scale": {}, "g_sq": {}, "p_sq": {}, "resid_sq": {}}
        for key in self.keys:
            b = self.buf[key]
            out["proj"][key] = b["proj"][:n].cpu().clone()
            out["col_scale"][key] = b["col_scale"][:n].cpu().clone()
            g, p_ = b["g_sq"][:n].cpu().clone(), b["p_sq"][:n].cpu().clone()
            out["g_sq"][key], out["p_sq"][key], out["resid_sq"][key] = g, p_, g - p_
        path = os.path.join(self.out_dir, f"gproj_s{self.steps[0]:07d}_e{self.steps[-1]:07d}.pt")
        tmp = path + ".tmp"
        torch.save(out, tmp)
        os.replace(tmp, path)
        self.steps, self.clip_coef, self.grad_l2 = [], [], []
        return path


def load_grad_proj(out_dir, keys=None, dequantize=True):
    """Concatenate a dump directory: one row per step, ascending; when two files hold the same step (a resume
    re-ran it) the newer file wins. Returns {"steps", "clip_coef", "grad_l2", "proj"|"proj_fp16"+"col_scale",
    "g_sq", "p_sq", "resid_sq"}; per-side entries are dicts keyed by basis key."""
    files = sorted(glob.glob(os.path.join(out_dir, "gproj_s*_e*.pt")), key=lambda f: (os.path.getmtime(f), f))
    if not files:
        raise FileNotFoundError(f"no gproj_s*_e*.pt in {out_dir}")
    rows = {}      # step -> (file idx, row)
    objs = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    for fi, o in enumerate(objs):
        for ri, s in enumerate(o["steps"].tolist()):
            rows[s] = (fi, ri)
    steps = sorted(rows)
    keys = keys or sorted(objs[0]["proj"])

    def gather(field, key=None):
        parts = [(objs[fi][field] if key is None else objs[fi][field][key])[ri] for fi, ri in (rows[s] for s in steps)]
        return torch.stack(parts)

    out = {"steps": torch.tensor(steps, dtype=torch.long), "clip_coef": gather("clip_coef"),
           "grad_l2": gather("grad_l2")}
    for field in ("g_sq", "p_sq", "resid_sq", "col_scale"):
        out[field] = {k: gather(field, k) for k in keys}
    if dequantize:
        out["proj"] = {k: gather("proj", k).float() * out["col_scale"][k][:, None, :] for k in keys}
    else:
        out["proj_fp16"] = {k: gather("proj", k) for k in keys}
    return out
