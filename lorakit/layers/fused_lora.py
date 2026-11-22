# Fused LoRA forward/backward for Llama-style SwiGLU MLP and attention projections.
#
# Adapted from Unsloth, unsloth/kernels/fast_lora.py (LoRA_MLP, LoRA_QKV, LoRA_W):
#   Copyright 2023-present Daniel Han-Chen & the Unsloth team. Licensed under the
#   Apache License, Version 2.0 (see lorakit/LICENSE-UNSLOTH).
# Modifications: rewritten for PEFT's factor orientation (A: (r, d_in), B: (d_out, r),
# y = x Wᵀ + s (x Aᵀ) Bᵀ); plain torch ops only (no Triton kernels, no quantized
# weights, no DoRA, no LoRA dropout / bias); a PEFT-precision mode that computes the
# LoRA branch in the adapter dtype (fp32), as PEFT does; the base Q/K/V weights are
# concatenated into one GEMM.
"""Fused LoRA layers (opt-in).

What is fused, per decoder layer:
  * MLP: one autograd.Function for gate/up/down. X is multiplied by the
    concatenated [A_gate; A_up] once; h = silu(e)·g is NOT saved but recomputed
    in backward from the saved e, g; dA/dB are written out by hand.
  * Attention: one Function for Q/K/V (one GEMM against [W_q; W_k; W_v] and one
    against [A_q; A_k; A_v]) and one for O.

Precision modes (``mode``):
  * ``"bf16"``  — Unsloth style: the LoRA branch runs in the activation dtype
    (A, B cast down each call); factor grads are rounded to bf16 then cast back
    to the factor dtype.
  * ``"fp32"``  — PEFT style: the LoRA branch runs in the factor dtype (fp32 when
    PEFT auto-casts adapters), the input is cast up, the sum is cast back.

Eligibility is checked on every call; anything outside the supported set (DoRA,
active dropout, several adapters, merged/disabled adapters, base bias, forward
hooks on the projection or its LoRA submodules) falls back to the stock forward.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("bf16", "fp32")


# ─── eligibility ────────────────────────────────────────────────────────────


def _has_hooks(m: nn.Module) -> bool:
    return bool(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                or getattr(m, "_backward_pre_hooks", None))


def lora_parts(proj: nn.Module):
    """(W, A, B, scaling) of a PEFT lora.Linear in the supported set, else None."""
    from peft.tuners.lora.layer import Linear as LoraLinear
    if type(proj) is not LoraLinear:
        return None
    if proj.disable_adapters or proj.merged:
        return None
    active = proj.active_adapters
    if len(active) != 1:
        return None
    name = active[0]
    if name not in proj.lora_A or proj.use_dora.get(name, False):
        return None
    if getattr(proj, "lora_bias", {}).get(name, False):
        return None
    drop = proj.lora_dropout[name]
    if not isinstance(drop, nn.Identity) and proj.training and drop.p > 0:
        return None
    base = proj.get_base_layer()
    if getattr(base, "bias", None) is not None:
        return None
    lA, lB = proj.lora_A[name], proj.lora_B[name]
    if any(_has_hooks(m) for m in (proj, base, lA, lB)):
        return None
    return base.weight, lA.weight, lB.weight, float(proj.scaling[name])


def _cdt(mode: str, x: torch.Tensor, A: torch.Tensor) -> torch.dtype:
    return A.dtype if mode == "fp32" else x.dtype


# ─── multi-projection (shared input) ────────────────────────────────────────


class LoRAMultiLinear(torch.autograd.Function):
    """Y_i = X W_iᵀ + s_i (X A_iᵀ) B_iᵀ for k projections reading the same X.

    One GEMM against [W_1; …; W_k] and one against [A_1; …; A_k]. Saves X and
    XA (T × Σr); the base and LoRA weights are references.
    """

    @staticmethod
    def forward(ctx, X, scalings, mode, *weights):
        Ws, As, Bs = weights[0::3], weights[1::3], weights[2::3]
        k = len(Ws)
        xdt = X.dtype
        cd = _cdt(mode, X, As[0])
        X2 = X.reshape(-1, X.shape[-1])
        Xc = X2.to(cd)
        Acat = torch.cat([A.to(cd) for A in As], 0)
        XA = Xc @ Acat.t()
        rs = [A.shape[0] for A in As]
        douts = [W.shape[0] for W in Ws]
        Wcat = Ws[0] if k == 1 else torch.cat(Ws, 0)
        base = (X2 @ Wcat.t()).split(douts, 1)
        XAs = XA.split(rs, 1)
        outs = []
        for b, xa, B, s in zip(base, XAs, Bs, scalings):
            y = (b + (xa @ B.to(cd).t()) * s).to(xdt)
            outs.append(y.view(*X.shape[:-1], y.shape[-1]))
        ctx.save_for_backward(X, XA, *weights)
        ctx.scalings, ctx.mode, ctx.k, ctx.rs, ctx.douts = scalings, mode, k, rs, douts
        return tuple(outs)

    @staticmethod
    def backward(ctx, *dYs):
        X, XA, *weights = ctx.saved_tensors
        Ws, As, Bs = weights[0::3], weights[1::3], weights[2::3]
        xdt = X.dtype
        cd = XA.dtype
        X2 = X.reshape(-1, X.shape[-1])
        dY2 = [
            (torch.zeros(X2.shape[0], d, dtype=xdt, device=X.device) if g is None
             else g.reshape(-1, g.shape[-1]))
            for g, d in zip(dYs, ctx.douts)
        ]
        XAs = XA.split(ctx.rs, 1)
        nA = ctx.needs_input_grad[3:]
        grads_w = []
        dXA_parts = []
        for i, (dY, xa, A, B, s) in enumerate(zip(dY2, XAs, As, Bs, ctx.scalings)):
            dYs_c = dY.to(cd) * s
            need_B = nA[3 * i + 2]
            dB = (dYs_c.t() @ xa).to(B.dtype) if need_B else None
            dXA_parts.append(dYs_c @ B.to(cd))
            grads_w.append([None, None, dB])
        dXA = torch.cat(dXA_parts, 1)
        Acat = torch.cat([A.to(cd) for A in As], 0)
        if any(nA[3 * i + 1] for i in range(ctx.k)):
            dAcat = dXA.t() @ X2.to(cd)
            for i, dA in enumerate(dAcat.split(ctx.rs, 0)):
                if nA[3 * i + 1]:
                    grads_w[i][1] = dA.to(As[i].dtype)
        dX = None
        if ctx.needs_input_grad[0]:
            Wcat = Ws[0] if ctx.k == 1 else torch.cat(Ws, 0)
            dYcat = dY2[0] if ctx.k == 1 else torch.cat(dY2, 1)
            dX = dYcat @ Wcat + (dXA @ Acat).to(xdt)
            dX = dX.view(X.shape)
        flat = [g for trip in grads_w for g in trip]
        return (dX, None, None, *flat)


# ─── SwiGLU MLP ─────────────────────────────────────────────────────────────


class LoRASwiGLUMLP(torch.autograd.Function):
    """out = down(silu(gate(X)) · up(X)) with LoRA on all three projections.

    e = gate(X), g = up(X), h = silu(e)·g. Saves X, e, g, XA_gu (T × 2r),
    hA (T × r); h is recomputed in backward.
    """

    @staticmethod
    def forward(ctx, X, scalings, mode, Wg, Ag, Bg, Wu, Au, Bu, Wd, Ad, Bd):
        sg, su, sd = scalings
        xdt = X.dtype
        cd = _cdt(mode, X, Ag)
        X2 = X.reshape(-1, X.shape[-1])
        Xc = X2.to(cd)
        Agu = torch.cat([Ag.to(cd), Au.to(cd)], 0)
        XA = Xc @ Agu.t()
        r_g = Ag.shape[0]
        XAg, XAu = XA[:, :r_g], XA[:, r_g:]
        e = (X2 @ Wg.t() + (XAg @ Bg.to(cd).t()) * sg).to(xdt)
        g = (X2 @ Wu.t() + (XAu @ Bu.to(cd).t()) * su).to(xdt)
        h = F.silu(e) * g
        hA = h.to(cd) @ Ad.to(cd).t()
        out = (h @ Wd.t() + (hA @ Bd.to(cd).t()) * sd).to(xdt)
        ctx.save_for_backward(X, e, g, XA, hA, Wg, Ag, Bg, Wu, Au, Bu, Wd, Ad, Bd)
        ctx.scalings, ctx.r_g = scalings, r_g
        return out.view(*X.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, dY):
        X, e, g, XA, hA, Wg, Ag, Bg, Wu, Au, Bu, Wd, Ad, Bd = ctx.saved_tensors
        sg, su, sd = ctx.scalings
        nig = ctx.needs_input_grad
        xdt = X.dtype
        cd = XA.dtype
        X2 = X.reshape(-1, X.shape[-1])
        dY2 = dY.reshape(-1, dY.shape[-1])
        # down projection
        dYs_c = dY2.to(cd) * sd
        h = F.silu(e) * g  # recompute, bitwise equal to forward
        dBd = (dYs_c.t() @ hA).to(Bd.dtype) if nig[11] else None
        dhA = dYs_c @ Bd.to(cd)
        dAd = (dhA.t() @ h.to(cd)).to(Ad.dtype) if nig[10] else None
        dh = dY2 @ Wd + (dhA @ Ad.to(cd)).to(xdt)
        # SwiGLU: same ops as eager autograd of silu(e) * g
        dg = dh * F.silu(e)
        de = torch.ops.aten.silu_backward(dh * g, e)
        # gate / up
        r_g = ctx.r_g
        XAg, XAu = XA[:, :r_g], XA[:, r_g:]
        de_c = de.to(cd) * sg
        dg_c = dg.to(cd) * su
        dBg = (de_c.t() @ XAg).to(Bg.dtype) if nig[5] else None
        dBu = (dg_c.t() @ XAu).to(Bu.dtype) if nig[8] else None
        dXA = torch.cat([de_c @ Bg.to(cd), dg_c @ Bu.to(cd)], 1)
        dAg = dAu = None
        if nig[4] or nig[7]:
            dA = dXA.t() @ X2.to(cd)
            dAg = dA[:r_g].to(Ag.dtype) if nig[4] else None
            dAu = dA[r_g:].to(Au.dtype) if nig[7] else None
        dX = None
        if nig[0]:
            Agu = torch.cat([Ag.to(cd), Au.to(cd)], 0)
            dX = (de @ Wg + dg @ Wu + (dXA @ Agu).to(xdt)).view(X.shape)
        return (dX, None, None, None, dAg, dBg, None, dAu, dBu, None, dAd, dBd)


# ─── module patches ─────────────────────────────────────────────────────────


def _parts_or_none(projs):
    parts = [lora_parts(p) for p in projs]
    if any(p is None for p in parts):
        return None
    return parts


def _multi(X, parts, mode):
    flat = []
    for W, A, B, _ in parts:
        flat += [W, A, B]
    return LoRAMultiLinear.apply(X, tuple(p[3] for p in parts), mode, *flat)


def _make_fused_mlp_cls(base_cls):
    class FusedLoRAMLP(base_cls):
        _fused_lora_mode: str = "bf16"

        def forward(self, x):
            parts = _parts_or_none((self.gate_proj, self.up_proj, self.down_proj))
            if parts is None or not isinstance(self.act_fn, nn.SiLU):
                return super().forward(x)
            (Wg, Ag, Bg, sg), (Wu, Au, Bu, su), (Wd, Ad, Bd, sd) = parts
            return LoRASwiGLUMLP.apply(
                x, (sg, su, sd), self._fused_lora_mode,
                Wg, Ag, Bg, Wu, Au, Bu, Wd, Ad, Bd)

    FusedLoRAMLP.__name__ = f"FusedLoRA{base_cls.__name__}"
    FusedLoRAMLP.__qualname__ = FusedLoRAMLP.__name__
    return FusedLoRAMLP


def _make_fused_attn_cls(base_cls, modeling):
    apply_rotary_pos_emb = modeling.apply_rotary_pos_emb
    eager_attention_forward = modeling.eager_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    class FusedLoRAAttention(base_cls):
        _fused_lora_mode: str = "bf16"

        def forward(self, hidden_states, position_embeddings, attention_mask,
                    past_key_values=None, cache_position=None, **kwargs):
            if "past_key_value" in kwargs:
                past_key_values = kwargs.pop("past_key_value")
            qkv = _parts_or_none((self.q_proj, self.k_proj, self.v_proj))
            o = _parts_or_none((self.o_proj,))
            if qkv is None or o is None or past_key_values is not None:
                return super().forward(
                    hidden_states, position_embeddings, attention_mask,
                    past_key_values=past_key_values,
                    cache_position=cache_position, **kwargs)
            mode = self._fused_lora_mode
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q, k, v = _multi(hidden_states, qkv, mode)
            query_states = q.view(hidden_shape).transpose(1, 2)
            key_states = k.view(hidden_shape).transpose(1, 2)
            value_states = v.view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(
                query_states, key_states, cos, sin)
            attention_interface = eager_attention_forward
            if self.config._attn_implementation != "eager":
                attention_interface = ALL_ATTENTION_FUNCTIONS[
                    self.config._attn_implementation]
            attn_output, attn_weights = attention_interface(
                self, query_states, key_states, value_states, attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling, **kwargs)
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            (attn_output,) = _multi(attn_output, o, mode)
            return attn_output, attn_weights

    FusedLoRAAttention.__name__ = f"FusedLoRA{base_cls.__name__}"
    FusedLoRAAttention.__qualname__ = FusedLoRAAttention.__name__
    return FusedLoRAAttention


_CLS_CACHE: dict = {}


def _fused_cls(kind, base_cls, modeling, mode):
    key = (kind, base_cls, mode)
    if key not in _CLS_CACHE:
        cls = (_make_fused_mlp_cls(base_cls) if kind == "mlp"
               else _make_fused_attn_cls(base_cls, modeling))
        cls._fused_lora_mode = mode
        _CLS_CACHE[key] = cls
    return _CLS_CACHE[key]


def apply_fused_lora(model: nn.Module, mode: str = "bf16") -> dict:
    """Swap the class of every Llama MLP / attention module under a PEFT model
    to its fused-LoRA subclass. Returns counts {"mlp": n, "attn": n}.

    Raises if nothing was patched (unsupported architecture). Supported:
    transformers' LlamaMLP / LlamaAttention (Llama-3.x).
    """
    if mode not in MODES:
        raise ValueError(f"fused_lora mode {mode!r} not in {MODES}")
    from transformers.models.llama import modeling_llama as ml
    counts = {"mlp": 0, "attn": 0}
    for mod in model.modules():
        if type(mod) is ml.LlamaMLP:
            mod.__class__ = _fused_cls("mlp", ml.LlamaMLP, ml, mode)
            counts["mlp"] += 1
        elif type(mod) is ml.LlamaAttention:
            mod.__class__ = _fused_cls("attn", ml.LlamaAttention, ml, mode)
            counts["attn"] += 1
    if counts["mlp"] == 0 and counts["attn"] == 0:
        raise ValueError(
            "apply_fused_lora: no LlamaMLP/LlamaAttention modules found; fused "
            "LoRA supports Llama-architecture models only.")
    return counts


def fused_call_counts(model: nn.Module) -> dict:
    """How many patched modules would take the fused path right now
    (eligibility of their projections), for asserting the branch ran."""
    out = {"mlp_fused": 0, "mlp_fallback": 0, "attn_fused": 0, "attn_fallback": 0}
    for mod in model.modules():
        name = type(mod).__name__
        if name.startswith("FusedLoRA") and hasattr(mod, "gate_proj"):
            ok = _parts_or_none((mod.gate_proj, mod.up_proj, mod.down_proj))
            out["mlp_fused" if ok else "mlp_fallback"] += 1
        elif name.startswith("FusedLoRA") and hasattr(mod, "q_proj"):
            ok = (_parts_or_none((mod.q_proj, mod.k_proj, mod.v_proj))
                  and _parts_or_none((mod.o_proj,)))
            out["attn_fused" if ok else "attn_fallback"] += 1
    return out


def remove_fused_lora(model: nn.Module) -> int:
    """Undo apply_fused_lora in place (restore the stock module classes)."""
    n = 0
    for mod in model.modules():
        cls = type(mod)
        if cls in _CLS_CACHE.values():
            mod.__class__ = cls.__mro__[1]
            n += 1
    return n
