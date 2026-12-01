"""Shared model-construction kernel used by both `train.py` and the
`scripts/bench/bench_optimizer_step.py` end-to-end timing harness.

The duplication that hurt previously lived here: attn_implementation
fallback, PEFT/UCV/SVD-oracle wrap, gradient checkpointing, bare-model
snapshot for `collect_lora_pairs`, DDP wrap order, and torch.compile
ordering. Centralizing it means features like packed_v1 mask plumbing,
MFU constants, and DDP wrap-order changes only have to land once.

What is NOT in the kernel (deliberately):
- Tokenizer / dataset / collator / sampler / dataloader construction —
  bench uses synthetic batches, train uses the real dataset.
- Optimizer construction — `lora_playground.optim.build_optimizer`
  is already the sole factory; both call sites use it directly with
  different kwarg subsets.
- `scheduler`, `wandb`, `profiler`, eval cadence, JSONL logging.
- Bench's specialized phase-timed step harness.

The train-only `run_one_train_step` here mirrors the inner grad-accum
loop in `train.py::main` so a single change to the per-step path
(e.g. zero_grad semantics, clip ordering) lands in one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterator

import os

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM

from .optim_step_timing import prof_range
from .ucv_layer import inject_ucv_adapters
from .utils import collect_dense_target_weights, freeze_all_except_targets


def _resolve_auto_attn() -> str:
    if not torch.cuda.is_available():
        return "sdpa"
    major = torch.cuda.get_device_capability()[0]
    if major >= 9:
        return "flash_attention_4"
    if major == 8:
        return "flash_attention_2"
    return "sdpa"


def batch_to_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def count_tokens(batch):
    return int((batch["labels"] != -100).sum().item())


def _apply_liger(model_name: str, fused_linear_ce: bool = False) -> str | None:
    """Family-dispatch Liger Kernel patches. Must be called BEFORE
    from_pretrained. Returns the patched family name."""
    name_lower = model_name.lower()
    kw = {"fused_linear_cross_entropy": fused_linear_ce}
    if "olmo" in name_lower:
        from liger_kernel.transformers import apply_liger_kernel_to_olmo2
        apply_liger_kernel_to_olmo2(**kw)
        return "olmo2"
    if "llama" in name_lower:
        from liger_kernel.transformers import apply_liger_kernel_to_llama
        apply_liger_kernel_to_llama(**kw)
        return "llama"
    if "qwen3" in name_lower:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3
        apply_liger_kernel_to_qwen3(**kw)
        return "qwen3"
    if "qwen2" in name_lower:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen2
        apply_liger_kernel_to_qwen2(**kw)
        return "qwen2"
    raise ValueError(
        f"--use_liger requested but no Liger family matches model_name={model_name!r}. "
        f"Supported substrings: olmo, llama, qwen2, qwen3."
    )


@dataclass
class PeftModel:
    """Outputs of build_peft_model.

    bare_model: PEFT/UCV/freeze + (optional) torch.compile, NEVER
                DDP-wrapped. This is what custom optimizers walk via
                collect_lora_pairs / collect_dense_target_weights.
    train_model: the model the forward pass goes through. Same as
                 bare_model in single-process mode; DDP-wrapped in
                 distributed mode.
    """
    bare_model: nn.Module
    train_model: nn.Module
    liger_applied: str | None
    resolved_attn: str
    dense_targets: list = field(default_factory=list)
    ucv_target_names: list[str] = field(default_factory=list)


def block_linear_names(model) -> list[str]:
    """Leaf names of the nn.Linear modules inside the transformer blocks (e.g. q_proj, ..., down_proj).

    PEFT refuses layers_to_transform when target_modules is the string 'all-linear', so a block-restricted
    adapter needs the explicit list; inside the blocks it selects the same modules as 'all-linear'."""
    return sorted({n.rsplit(".", 1)[-1] for n, m in model.named_modules()
                   if isinstance(m, nn.Linear) and ".layers." in n})


def build_peft_model(
    *,
    model_name: str,
    training_mode: str = "lora",
    target_modules,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float = 0.0,
    lora_layers: list[int] | None = None,
    dtype: torch.dtype | None,
    attn_implementation: str | None = "sdpa",
    use_liger: bool = False,
    liger_flce: bool = False,
    gradient_checkpointing: bool = False,
    compile_mode: str | None = None,
    random_init_base: bool = False,
    random_init_overrides: str | None = None,
    fused_lora: str = "off",
    device: torch.device,
    world_size: int = 1,
    local_rank: int = 0,
) -> PeftModel:
    """Single source of truth for model construction.

    Steps (in order):
      1. Liger Kernel patch (if requested) — must run BEFORE from_pretrained.
      2. AutoModelForCausalLM.from_pretrained with attn_implementation
         fallback chain (flash_attention_4 → flash_attention_2 → sdpa).
      3. use_cache=False (training never wants KV cache).
      4. PEFT wrap / UCV inject / SVD-oracle freeze, dispatched on
         training_mode.
      5. .to(device).
      6. gradient_checkpointing (after PEFT, before DDP/compile).
      7. Snapshot `bare_model` reference (the un-DDP-un-compile model).
      8. DDP wrap (if world_size > 1) — BEFORE compile (PyTorch 2.x
         recommended order).
      9. torch.compile (if compile_mode is not None).

    `fused_lora` ("off" | "bf16" | "fp32"): after the PEFT wrap, swap Llama
    MLP/attention modules to lorakit's fused-LoRA subclasses (lora mode only).
    "off" touches nothing.

    `compile_mode=None` means no compile. `compile_mode="default"` runs
    torch.compile with default mode. Other strings forward to
    torch.compile(mode=...).
    """
    # 1. Liger patching MUST happen before from_pretrained.
    liger_applied = None
    if use_liger:
        liger_applied = _apply_liger(model_name, fused_linear_ce=liger_flce)
        print(f"# Liger Kernel applied: family={liger_applied}", flush=True)

    # 2. Resolve attn_implementation, with auto-detect + fallback chain.
    # `attn_implementation=None` skips the key entirely (HF default).
    model_kwargs = {"dtype": dtype} if dtype is not None else {}
    attn_impl = attn_implementation
    if attn_impl == "auto":
        attn_impl = _resolve_auto_attn()
        print(f"# attn_implementation=auto resolved to {attn_impl}", flush=True)
    if attn_impl is not None:
        model_kwargs["attn_implementation"] = attn_impl
    fallback_chain = {
        "flash_attention_4": "flash_attention_2",
        "flash_attention_2": "sdpa",
    }
    while True:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
            break
        except (ImportError, ValueError) as e:
            cur = model_kwargs.get("attn_implementation")
            nxt = fallback_chain.get(cur) if cur is not None else None
            if nxt is None:
                raise
            print(f"# {cur} unavailable ({e}); falling back to {nxt}", flush=True)
            model_kwargs["attn_implementation"] = nxt

    # 2b. Optional: same architecture, freshly initialized base weights (no pretraining), seeded for reproducibility.
    if random_init_base:
        cfg = model.config
        del model
        for kv in (random_init_overrides or "").split(","):
            if kv.strip():
                k, v = kv.split("=")
                old = getattr(cfg, k.strip())
                setattr(cfg, k.strip(), type(old)(v) if old is not None else int(v))
        if random_init_overrides:
            print(f"# random_init_base: config overrides {random_init_overrides}", flush=True)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, **model_kwargs)
        print("# random_init_base: base weights re-initialized from config (seed 0)", flush=True)

    # 3.
    model.config.use_cache = False

    # 4. + 5. PEFT / UCV / SVD-oracle dispatch + .to(device).
    dense_targets: list = []
    ucv_target_names: list[str] = []
    if training_mode == "lora":
        if lora_layers is not None and target_modules == "all-linear":
            target_modules = block_linear_names(model)
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            layers_to_transform=lora_layers,      # None: every transformer block; else only these block indices
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)
        model.to(device)
        if fused_lora != "off":
            from lorakit.layers.fused_lora import apply_fused_lora
            counts = apply_fused_lora(model, mode=fused_lora)
            print(f"# fused_lora={fused_lora}: patched {counts}", flush=True)
    elif training_mode == "ucv":
        model.to(device)
        ucv_injected = inject_ucv_adapters(
            model,
            target_modules=target_modules,
            r=lora_r,
            alpha=lora_alpha,
        )
        ucv_target_names = [name for name, _ in ucv_injected]
    else:
        # svd_step_oracle / svd_cumulative_oracle / galore — unfreeze
        # dense targets, freeze the rest. Optimizer takes dense_targets
        # via build_optimizer kwargs.
        model.to(device)
        dense_targets = collect_dense_target_weights(model, target_modules)
        freeze_all_except_targets(model, dense_targets)

    if fused_lora != "off" and training_mode != "lora":
        raise ValueError(
            f"--fused_lora {fused_lora} requires --training_mode lora "
            f"(got {training_mode})")

    # 6.
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    # 7. Save a reference to the un-DDP-un-compile-wrapped model. The
    # custom optimizers walk model.named_modules() to find lora_A/lora_B
    # parameters; passing the bare PEFT model avoids needing to pierce
    # DDP/compile wrappers later. The actual training forward/backward
    # still goes through the DDP+compile wrappers below.
    bare_model = model

    # 8. DDP BEFORE compile (recommended order in PyTorch 2.x). DDP
    # installs gradient hooks that all-reduce param.grad during backward;
    # this keeps Adam-family optimizer state synchronized across ranks
    # by construction.
    train_model = bare_model
    if world_size > 1:
        ddp_kwargs = (
            {"device_ids": [local_rank], "output_device": local_rank}
            if device.type == "cuda" else {}
        )
        train_model = DDP(bare_model, **ddp_kwargs)

    # 9.
    if compile_mode is not None:
        compile_kwargs = {}
        if compile_mode != "default":
            compile_kwargs["mode"] = compile_mode
        train_model = torch.compile(train_model, **compile_kwargs)

    # PeftModel proxies .config to the base HF model; bare HF models have
    # .config directly. Both paths expose ._attn_implementation.
    resolved_attn = getattr(bare_model.config, "_attn_implementation", attn_impl)
    return PeftModel(
        bare_model=bare_model,
        train_model=train_model,
        liger_applied=liger_applied,
        resolved_attn=resolved_attn,
        dense_targets=dense_targets,
        ucv_target_names=ucv_target_names,
    )


def run_one_train_step(
    train_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_iter: Iterator,
    train_loader,
    *,
    grad_accum_steps: int,
    max_grad_norm: float | None,
    device: torch.device,
    pre_step_callback: Callable[[], None] | None = None,
    capture_factor_microbatch_grads: bool = False,
    step_fn: Callable[[], None] | None = None,
    grad_probe: Callable[..., None] | None = None,
) -> tuple[float, int, Iterator, dict]:
    """One macro-step of training (train.py only).

    Sequence:
      zero_grad(set_to_none=True)
      → grad_accum × (next-batch, fwd, scaled bwd), skipping batches with
        zero supervised tokens
      → optional grad-clip
      → optimizer.step()

    Returns (step_loss_weighted_sum, step_tokens, train_iter). The iter
    is returned because StopIteration triggers a fresh `iter(train_loader)`
    that the caller needs to thread back through subsequent steps.

    Caller is responsible for: scheduler.step(), profiler.step(),
    eval cadence, JSONL logging, wandb. Bench does NOT use this helper —
    its specialized timing harness is in scripts/bench/bench_optimizer_step.py.

    grad_probe (diagnostic, --grad_proj_dump): called immediately before optimizer.step() with
    clip_coef (the global-norm clip coefficient, 1.0 without clipping), grad_l2 (pre-clip global norm) and
    grad_scale (the fused-clip tensor the optimizer multiplies into p.grad where it reads it, else None, in which
    case p.grad already holds the consumed gradient). Read-only; it does not change the fused-clip decision.
    """
    with prof_range("zero_grad"):
        optimizer.zero_grad(set_to_none=True)
    factor_pairs = getattr(optimizer, "pairs", None)
    if capture_factor_microbatch_grads and not factor_pairs:
        raise ValueError(
            "factor microbatch-gradient capture requires optimizer.pairs")
    captured_microbatch_grads = [] if capture_factor_microbatch_grads else None
    previous_factor_grads = (
        [(torch.zeros_like(A, dtype=torch.float32),
          torch.zeros_like(B, dtype=torch.float32)) for A, B in factor_pairs]
        if capture_factor_microbatch_grads else None
    )
    step_loss = 0.0
    step_tokens = 0
    grad_loss_sum = 0.0          # sum of microbatch mean losses: grad_loss_sum / G is the loss the gradient is of
    skipped_zero_token_microbatches = 0
    mb_losses, mb_tokens = [], []     # device losses, read back with ONE sync after the loop
    # LORA_OVERLAP_BENCH=1: TIMING-ONLY ceiling of overlapping the optimizer with backward. The step is launched on a
    # side stream just before the last microbatch's backward (it reads gradients still being written, so the run's
    # numbers are meaningless) and the regular step is skipped. Never set in a real run.
    overlap = os.environ.get("LORA_OVERLAP_BENCH") == "1"
    side = None
    for _mb in range(grad_accum_steps):
        with prof_range("data"):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            # Count on the host copy, before the device transfer: the same integer, and no
            # per-microbatch device sync (a `.item()` on the device labels waited for the
            # previous microbatch's backward before the next forward could be queued).
            tokens = count_tokens(batch)
            batch = batch_to_device(batch, device)
        if tokens == 0:
            # Cross-entropy over an all-ignored-label batch is NaN in HF
            # causal-LM heads. It contributes no supervised objective, so skip
            # the forward/backward pass instead of poisoning the loss window.
            skipped_zero_token_microbatches += 1
            if capture_factor_microbatch_grads:
                captured_microbatch_grads.append([
                    (torch.zeros_like(gA), torch.zeros_like(gB))
                    for gA, gB in previous_factor_grads
                ])
            continue
        with prof_range("forward"):
            outputs = train_model(**batch)
        if overlap and _mb == grad_accum_steps - 1:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), prof_range("overlap_opt_launch"):
                optimizer.step()
        with prof_range("backward"):
            (outputs.loss / grad_accum_steps).backward()
        if side is not None:
            torch.cuda.current_stream().wait_stream(side)
        if capture_factor_microbatch_grads:
            current_factor_grads = [
                (A.grad.detach().float().clone(), B.grad.detach().float().clone())
                for A, B in factor_pairs
            ]
            # The production backward scales every microbatch loss by 1/G.
            # Difference consecutive accumulated-grad snapshots, then undo that
            # scale so the arithmetic mean of these G records is the aggregate
            # train gradient.  A skipped zero-token microbatch contributes an
            # explicit zero record above and therefore keeps the same 1/G weight.
            captured_microbatch_grads.append([
                (grad_accum_steps * (gA - prevA),
                 grad_accum_steps * (gB - prevB))
                for (gA, gB), (prevA, prevB)
                in zip(current_factor_grads, previous_factor_grads)
            ])
            previous_factor_grads = current_factor_grads
        mb_losses.append(outputs.loss.detach())
        mb_tokens.append(tokens)

    if mb_losses:
        # One host read for all microbatch losses. stack + tolist gives each loss's exact
        # float value (same dtype, no arithmetic), and the sums below run in the original
        # per-microbatch order, so the logged values are bitwise those of a float() per
        # microbatch.
        with prof_range("loss_sync"):
            mb_vals = torch.stack(mb_losses).tolist()
        for mb_loss, tokens in zip(mb_vals, mb_tokens):
            step_loss += mb_loss * tokens
            grad_loss_sum += mb_loss
            step_tokens += tokens

    if step_tokens == 0:
        raise RuntimeError(
            "All gradient-accumulation microbatches had zero supervised tokens; "
            "cannot take an optimizer step."
        )

    # Pre-step global norm probe — covers every optimizer (param + raw grad
    # L2, count of non-finite grad entries) regardless of optimizer family.
    # Caller decides whether to emit the returned dict; computation is cheap
    # (one foreach_norm pass over trainable params).
    stacked = _stacked_buffers(train_model, optimizer)
    with prof_range("global_norms"):
        norm_stats = _compute_global_norms(train_model, stacked)
    if skipped_zero_token_microbatches:
        norm_stats = dict(norm_stats)
        norm_stats["skipped_zero_token_microbatches"] = skipped_zero_token_microbatches

    if capture_factor_microbatch_grads:
        # Diagnostic-only transient payload.  Keep the exact pre-clip aggregate
        # beside the individual microbatch records so tests and diagnostics can
        # audit the capture without reading a subsequently clipped gradient.
        optimizer._factor_microbatch_grads = {
            "grads": captured_microbatch_grads,
            "aggregate_grads": [
                (A.grad.detach().float().clone(), B.grad.detach().float().clone())
                for A, B in factor_pairs
            ],
            "microbatch_count": int(grad_accum_steps),
            "valid_microbatch_count": int(
                grad_accum_steps - skipped_zero_token_microbatches),
        }

    # fused clip: an optimizer with stacked state multiplies its grads by `grad_scale_buf` where it reads them, so
    # the clip coefficient is handed over instead of a read-and-write pass over every gradient. Only when nothing
    # reads p.grad between the clip and the step.
    fused = (stacked is not None and hasattr(optimizer, "grad_scale_buf") and pre_step_callback is None
             and not capture_factor_microbatch_grads and not hasattr(optimizer, "set_step_loss"))
    if max_grad_norm and max_grad_norm > 0:
        if fused:
            g_l2 = norm_stats["grad_l2"]
            optimizer.grad_scale_buf.fill_(min(1.0, max_grad_norm / (g_l2 + 1e-6)) if g_l2 == g_l2 else float("nan"))
        elif stacked is not None:
            # the total grad norm was just computed from the same buffers (norm_stats["grad_l2"]): reuse it instead
            # of a second full read of every gradient
            _clip_grad_norm_buffers(stacked[1], max_grad_norm, total=norm_stats.get("grad_l2"))
        else:
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), max_grad_norm)
    if pre_step_callback is not None:
        pre_step_callback()
    if hasattr(optimizer, "set_step_loss"):
        # Polyak-step wrappers (schedule_free.ScheduleFreeWrapper) need F_t, the loss whose gradient is in p.grad.
        optimizer.set_step_loss(grad_loss_sum / grad_accum_steps)
    if getattr(optimizer, "_dmp_on", False):
        # kl-lowrank-polar-lora --damped_placement: this step's loss-bearing token count (labels != -100), the N_tok
        # of the boundary damping rule, before the step whose refresh may form θ̃
        optimizer.damped_observe_tokens(step_tokens)
    if grad_probe is not None and not overlap:
        _g_l2 = norm_stats.get("grad_l2", float("nan"))
        _coef = (min(1.0, max_grad_norm / (_g_l2 + 1e-6)) if (max_grad_norm and max_grad_norm > 0) else 1.0)
        grad_probe(clip_coef=_coef, grad_l2=_g_l2, grad_scale=optimizer.grad_scale_buf if fused else None)
    try:
        # step_fn: opt-in timing wrapper (lora_playground/optim_step_timing.py); None = production.
        if overlap:          # already ran, overlapped with backward; keep the timer's ranges and syncs
            inst = optimizer.__dict__.get("step", None)
            optimizer.step = lambda *a, **k: None
            try:
                (step_fn or optimizer.step)()
            finally:
                if inst is None:
                    del optimizer.step
                else:
                    optimizer.step = inst
        elif step_fn is None:
            optimizer.step()
        else:
            step_fn()
    finally:
        if fused:
            optimizer.grad_scale_buf.fill_(1.0)     # a later step outside this loop must not reuse the coefficient
        # Diagnostic-only transient state must not survive a step or enter a
        # checkpoint. The optimizer consumes it while emitting its shadow event.
        for transient_name in (
                "_heldout_factor_grads", "_factor_microbatch_grads"):
            if hasattr(optimizer, transient_name):
                delattr(optimizer, transient_name)
    return step_loss, step_tokens, train_iter, norm_stats


def _stacked_buffers(model: nn.Module, optimizer):
    """(param buffers, grad buffers) when the optimizer stores every trainable parameter and its grad as views into
    stacked buffers (`stacked_param_grad_buffers`: kl-lowrank-polar-lora --cw_stacked_state, dimuon-lora
    --dimuon_stacked_state) and those buffers cover exactly the trainable parameters, else None. The global norms
    and the clip then run as one pass per buffer instead of one foreach launch per tensor."""
    hook = getattr(optimizer, "stacked_param_grad_buffers", None)
    if hook is None:
        return None
    got = hook()
    if got is None:
        return None
    pbufs, gbufs = got
    params = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != sum(b.numel() for b in pbufs):
        return None
    return pbufs, gbufs


def _clip_grad_norm_buffers(gbufs, max_norm: float, total=None):
    """torch.nn.utils.clip_grad_norm_ (L2, error_if_nonfinite=False) on grad buffers: the same total norm (a norm of
    the per-buffer norms) and the same clamped coefficient max_norm / (total + 1e-6), applied in place. `total`: an
    already computed total norm (a python float, e.g. `_compute_global_norms`' grad_l2 of the same buffers)."""
    if total is None:
        total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gbufs]))
    else:
        total = torch.tensor(total, dtype=torch.float32, device=gbufs[0].device)
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for g in gbufs:
        g.mul_(coef)
    return total


def _compute_global_norms(model: nn.Module, stacked=None) -> dict:
    """Global L2 norm of trainable params and their gradients, plus a
    count of non-finite grad entries. Returns a dict (may be empty if
    no trainable params have grads, e.g. the very first step before
    backward).

    One host sync per call (it was one per grad tensor): the per-tensor norms
    are one multi-tensor (foreach) pass each, and the global norms are reduced
    on the device and read back together. The non-finite count stays exact
    without a per-tensor `isfinite().sum()`: a tensor with any NaN/inf entry
    has a non-finite L2 norm, so a tensor whose norm is finite contributes 0,
    and only tensors with a non-finite norm (rare) are counted entry by entry."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return {}
    grads = [p.grad for p in params if p.grad is not None]
    n_with_grad = len(grads)
    if stacked is not None and n_with_grad == len(params):     # one norm per buffer (`_stacked_buffers`)
        params, grads = list(stacked[0]), list(stacked[1])

    def f32(ts):
        return [t.detach() if t.dtype == torch.float32 else t.detach().float() for t in ts]

    param_l2 = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(f32(params))))
    out = {"n_params_with_grad": n_with_grad}
    if not grads:
        out["param_l2"] = float(param_l2)
        return out
    g_norms = torch.stack(torch._foreach_norm(f32(grads)))
    grad_l2 = torch.linalg.vector_norm(g_norms)
    finite = torch.isfinite(g_norms)
    p_l2, g_l2, n_bad_tensors = torch.stack(
        [param_l2, grad_l2, (~finite).sum().float()]).tolist()
    out["param_l2"] = p_l2
    out["grad_l2"] = g_l2
    # Count non-finite ENTRIES across all grad tensors, not the number of
    # grad tensors that contain any non-finite.
    if n_bad_tensors == 0:
        out["n_non_finite_grads"] = 0
    else:
        bad = [g for g, ok in zip(grads, finite.tolist()) if not ok]
        out["n_non_finite_grads"] = int(sum((~torch.isfinite(g)).sum().item() for g in bad))
    return out
