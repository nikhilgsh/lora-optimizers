import argparse
import json
import contextlib
import functools
import math
import os
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    get_scheduler,
    set_seed,
)

from .checkpoint import (
    ckpt_dir_for_step,
    load_checkpoint,
    prune_checkpoints,
    restore_rng_state,
    retain_only_checkpoints,
    save_checkpoint,
)
from .persist_probe import StepGramProbe, keep_frac_steps
from ml_utils.checkpoint import write_handoff as _mq_write_handoff, yield_requested as _mq_yield_requested
from ml_utils.multiqueue import YIELD_EXIT as MQ_YIELD_EXIT

from .data import PackingCollator, PadToMaxCollator, pack_documents
from .distributed import (
    all_reduce_mean,
    cleanup as dist_cleanup,
    get_rank,
    get_world_size,
    init_distributed,
    is_main,
)
from .mfu import (
    compute_mfu,
    count_total_params,
    device_peak_tflops,
    flops_per_token_for_mode,
)
from .optim import (
    MSIGN_CHOICES,
    OPTIMIZER_CHOICES,
    PRECOND_CHOICES,
    build_optimizer,
    optimizer_config_dict,
    optimizer_effective_config,
)
from .publication_semantics import build_optimizer_variant_semantics_payload
from .optim_diagnostics import adapter_norms, factor_update_geometry, merged_step_norms, merged_step_parts, merged_step_spectra, snapshot_lora_factors
from .spectral import sigma_max_power_iter
from .utils import collect_lora_pairs_named
from .publication_identity import LORA_INIT_B_CHOICES
from .run_registry import register_run_log
from .run_schema import (
    ATTEMPT_ID_ENV,
    CHECKPOINT_IDENTITY_ENV,
    attempt_metadata,
    semantic_revisions,
)
from .training_kernel import (
    batch_to_device,
    build_peft_model,
    count_tokens,
    run_one_train_step,
)


TRAINING_MODES = ("lora", "svd_step_oracle", "svd_cumulative_oracle", "galore", "ucv")
DATA_PIPELINE_VERSIONS = ("packed_v1.1", "packed_v1", "unpacked_v0")
MQ_YIELD_CHECK_EVERY = 10   # steps between checks for a multiqueue migration request (one stat each)


def _current_attempt_metadata(args) -> dict:
    """Resolve one execution attempt without inferring a resume parent.

    Submission tooling supplies stable per-task checkpoint identity and a new
    attempt ID on every launch. Direct invocations still get explicit IDs: a
    checkpoint/resume path is a stable local lineage namespace, while a run
    that cannot resume uses its own attempt as the namespace. The actual
    parent is filled only after ``load_checkpoint`` succeeds and is emitted in
    the resume event, never guessed here from the presence of ``--resume_from``.
    """
    attempt_id = os.environ.get(ATTEMPT_ID_ENV) or f"local-{uuid.uuid4().hex}"
    checkpoint_identity = os.environ.get(CHECKPOINT_IDENTITY_ENV)
    if not checkpoint_identity:
        checkpoint_path = args.checkpoint_dir or args.resume_from
        checkpoint_identity = (
            f"local-checkpoint:{Path(checkpoint_path).resolve()}"
            if checkpoint_path
            else f"nonresumable:{attempt_id}"
        )
    return attempt_metadata(
        attempt_id=attempt_id,
        checkpoint_identity=checkpoint_identity,
    )


class _SkipBatches:
    """A batch sampler that draws and discards the first n index batches of batch_sampler, then yields the rest."""

    def __init__(self, batch_sampler, n):
        self.batch_sampler, self.n = batch_sampler, int(n)

    def __iter__(self):
        it = iter(self.batch_sampler)
        for _ in range(self.n):
            next(it)
        yield from it

    def __len__(self):
        return max(len(self.batch_sampler) - self.n, 0)


def skip_batches_loader(loader, n):
    """A DataLoader over the dataset of loader whose iterator starts at batch n of the stream iter(loader) would
    produce. The skipped batches are consumed as indices only (no dataset fetch, no collation). The global RNG is
    consumed in the same order as iter(loader) followed by n next() calls (loader base seed, then the shuffle seed),
    so batch n onward is identical; requires n < len(loader) (no epoch wrap)."""
    if n >= len(loader.batch_sampler):
        raise ValueError(f"skip_batches_loader: n = {n} >= {len(loader.batch_sampler)} batches in one pass")
    return DataLoader(loader.dataset, batch_sampler=_SkipBatches(loader.batch_sampler, n),
                      collate_fn=loader.collate_fn, num_workers=loader.num_workers, pin_memory=loader.pin_memory)


def _resume_replays_original_dataloader(args) -> bool:
    return bool(
        getattr(args, "resume_replay_original_dataloader", False)
        or getattr(args, "resume_debug_replay", False)
    )


def _resume_restores_rng_state(args) -> bool:
    return bool(getattr(args, "resume_debug_replay", False))


def _resume_lineage_event(
    attempt: dict,
    resume_state: dict,
    *,
    allow_checkpoint_fork: bool = False,
) -> dict:
    """Describe an ordinary resume or an explicitly allowed checkpoint fork.

    A frozen-slot ablation starts from a dynamic run's checkpoint but has a
    different semantic configuration and destination identity. It is a new
    lineage root with recorded source provenance, not a mergeable child of the
    dynamic run. Later resumes from its own destination remain ordinary
    parent-linked continuations.
    """
    source_identity = resume_state.get("checkpoint_identity")
    destination_identity = attempt["checkpoint_identity"]
    is_fork = (
        source_identity is not None
        and source_identity != destination_identity
    )
    if is_fork and not allow_checkpoint_fork:
        raise ValueError(
            "checkpoint lineage mismatch: current attempt declares "
            f"{destination_identity!r}, but loaded checkpoint declares "
            f"{source_identity!r}"
        )

    source_attempt = resume_state.get("attempt_id")
    if not is_fork and source_attempt == attempt["attempt_id"]:
        raise ValueError(
            "checkpoint attempt metadata would create a self-parent "
            f"lineage for {attempt['attempt_id']!r}"
        )

    event = {
        "event": "resume",
        "attempt_id": attempt["attempt_id"],
        "resume_parent_attempt_id": None if is_fork else source_attempt,
        "checkpoint_identity": destination_identity,
        "checkpoint_metadata_explicit": bool(
            source_attempt is not None and source_identity is not None
        ),
        "resumed_from_step": resume_state["step"],
        "resumed_from_total_tokens": resume_state["total_tokens"],
        "resume_segment": resume_state["resume_segment"] + 1,
        "ckpt_path": resume_state["ckpt_path"],
    }
    if is_fork:
        event.update({
            "resume_kind": "checkpoint_fork",
            "fork_parent_attempt_id": source_attempt,
            "source_checkpoint_identity": source_identity,
        })
    return event


def format_example_with_boundary(example):
    """Return (prompt_text, response_text). Mirrors `format_example` but
    keeps the prompt/response boundary explicit so the tokenizer can
    record `prompt_len` for prompt-masking under packed_v1."""
    if "prompt" in example and "completion" in example:
        return example["prompt"].strip() + "\n", example["completion"].strip()
    if "instruction" in example and "response" in example:
        return (
            f"Instruction:\n{example['instruction']}\n\nResponse:\n",
            example["response"],
        )
    if "prompt" in example and "response" in example:
        return example["prompt"].strip() + "\n", example["response"].strip()
    if "instruction" in example and "output" in example:
        pieces = [f"Instruction:\n{example['instruction']}"]
        inp = example.get("input")
        if isinstance(inp, str) and inp.strip():
            pieces.append(f"Input:\n{inp}")
        prompt = "\n\n".join(pieces) + "\n\nResponse:\n"
        return prompt, example["output"]
    # No clean boundary available — treat whole text as response (no prompt
    # mask). Matches the LM-style loss; downstream cfg records this as a
    # "no_boundary" case so analysis can flag it.
    if "prompt" in example and isinstance(example["prompt"], str):
        return "", example["prompt"]
    for key in ("text", "content", "code"):
        if key in example and isinstance(example[key], str):
            return "", example[key]
    return "", "\n".join(f"{k}: {v}" for k, v in example.items() if isinstance(v, str))


def format_example(example):
    if "prompt" in example and "completion" in example:
        return f"{example['prompt'].strip()}\n{example['completion'].strip()}"
    if "instruction" in example and "response" in example:
        return f"Instruction:\n{example['instruction']}\n\nResponse:\n{example['response']}"
    if "prompt" in example and "response" in example:
        return f"{example['prompt'].strip()}\n{example['response'].strip()}"
    if "prompt" in example and isinstance(example["prompt"], str):
        return example["prompt"]
    if "instruction" in example and "output" in example:
        pieces = [f"Instruction:\n{example['instruction']}"]
        inp = example.get("input")
        if isinstance(inp, str) and inp.strip():
            pieces.append(f"Input:\n{inp}")
        pieces.append(f"Response:\n{example['output']}")
        return "\n\n".join(pieces)
    for key in ("text", "content", "code"):
        if key in example and isinstance(example[key], str):
            return example[key]
    return "\n".join(f"{k}: {v}" for k, v in example.items() if isinstance(v, str))


def parse_lora_layers(value):
    """'8,9,10' -> [8, 9, 10] (sorted, unique); empty or None -> None (every block)."""
    if value is None or str(value).strip() == "":
        return None
    out = sorted({int(x) for x in str(value).split(",") if x.strip() != ""})
    if any(i < 0 for i in out):
        raise ValueError(f"--lora_layers takes non-negative block indices, got {value!r}")
    return out


def parse_target_modules(value):
    if value == "all-linear":
        return value
    return [item.strip() for item in value.split(",") if item.strip()]


def select_prefix(dataset, limit):
    if limit is None or limit <= 0 or len(dataset) <= limit:
        return dataset
    return dataset.select(range(limit))


def load_splits(args):
    if args.train_file:
        data_files = {"train": args.train_file}
        if args.eval_file:
            data_files[args.eval_split] = args.eval_file
        raw = load_dataset("json", data_files=data_files)
    else:
        raw = load_dataset(args.dataset_name, args.dataset_config) if args.dataset_config else load_dataset(args.dataset_name)
    if not isinstance(raw, DatasetDict):
        raise ValueError("Expected load_dataset without split to return a DatasetDict.")

    if args.train_split not in raw:
        raise ValueError(f"Train split '{args.train_split}' not found. Available splits: {list(raw)}")

    train = raw[args.train_split]
    if args.eval_split in raw:
        eval_dataset = raw[args.eval_split]
    elif "validation" in raw:
        eval_dataset = raw["validation"]
    elif "test" in raw:
        eval_dataset = raw["test"]
    else:
        split = train.train_test_split(test_size=args.eval_fraction, seed=args.seed, shuffle=True)
        train = split["train"]
        eval_dataset = split["test"]

    train = select_prefix(train.shuffle(seed=args.seed), args.max_train_samples)
    eval_dataset = select_prefix(eval_dataset.shuffle(seed=args.seed + 1), args.max_eval_samples)
    return train, eval_dataset


def tokenize_splits(train, eval_dataset, tokenizer, args):
    """Legacy unpacked_v0 tokenization. Emits a single `input_ids` column;
    no prompt/response boundary tracked. Kept for back-compat with runs at
    `--data_pipeline_version unpacked_v0`."""
    def add_text(batch):
        keys = list(batch.keys())
        rows = [
            {key: batch[key][index] for key in keys}
            for index in range(len(batch[keys[0]]))
        ]
        return {"sample_text": [format_example(row) for row in rows]}

    def tokenize(batch):
        return tokenizer(
            batch["sample_text"],
            max_length=args.max_seq_length,
            truncation=True,
            add_special_tokens=True,
        )

    train_text = train.map(add_text, batched=True, remove_columns=train.column_names, desc="Formatting train")
    eval_text = eval_dataset.map(add_text, batched=True, remove_columns=eval_dataset.column_names, desc="Formatting eval")
    train_tok = train_text.map(tokenize, batched=True, remove_columns=train_text.column_names, desc="Tokenizing train")
    eval_tok = eval_text.map(tokenize, batched=True, remove_columns=eval_text.column_names, desc="Tokenizing eval")
    return train_tok, eval_tok


def tokenize_splits_with_boundary(train, eval_dataset, tokenizer, args):
    """packed_v1 tokenization. Emits `input_ids` (variable length, no
    padding) plus `prompt_len` (int, # tokens to mask in `labels` so the
    loss only sees response positions). Truncation is applied to the
    response side; if the prompt alone exceeds `max_seq_length` the
    document is dropped (rare on Magicoder; logged at end)."""

    def tok(batch):
        keys = list(batch.keys())
        rows = [
            {key: batch[key][index] for key in keys}
            for index in range(len(batch[keys[0]]))
        ]
        out_ids: list[list[int]] = []
        out_pl: list[int] = []
        for row in rows:
            prompt, response = format_example_with_boundary(row)
            prompt_ids = tokenizer(
                prompt, add_special_tokens=True
            )["input_ids"] if prompt else []
            response_ids = tokenizer(
                response, add_special_tokens=False
            )["input_ids"] if response else []
            full = prompt_ids + response_ids
            if len(full) > args.max_seq_length:
                # Truncate from the response side. If even the prompt is
                # too long, the doc has 0 response tokens and contributes
                # no supervised objective.
                full = full[: args.max_seq_length]
            prompt_len = min(len(prompt_ids), len(full))
            if len(full) == 0 or prompt_len >= len(full):
                continue
            out_ids.append(full)
            out_pl.append(prompt_len)
        return {"input_ids": out_ids, "prompt_len": out_pl}

    num_proc = getattr(args, "tokenize_num_proc", None) or None
    train_tok = train.map(
        tok, batched=True, remove_columns=train.column_names,
        desc="Tokenizing train (with boundary)", num_proc=num_proc,
    )
    eval_tok = eval_dataset.map(
        tok, batched=True, remove_columns=eval_dataset.column_names,
        desc="Tokenizing eval (with boundary)", num_proc=num_proc,
    )
    return train_tok, eval_tok


def pack_train_dataset(train_tok, seq_length: int, pad_token_id: int):
    """Convert a per-doc tokenized HF Dataset into packed-slot rows.

    Pulls input_ids + prompt_len for every doc, runs greedy first-fit
    packing, returns a HF Dataset where each row is one packed slot
    (input_ids, labels, position_ids, doc_lens, all length seq_length
    except doc_lens which is variable).
    """
    from datasets import Dataset
    docs = [
        {"input_ids": row["input_ids"], "prompt_len": int(row["prompt_len"])}
        for row in train_tok
    ]
    slots = pack_documents(docs, seq_length=seq_length, pad_token_id=pad_token_id)
    return Dataset.from_list(slots)


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def _smin_gram(G):
    """sqrt of the smallest eigenvalue of a PSD Gram, float64 on CPU; NaN if eigvalsh still fails (diagnostic only)."""
    try:
        return torch.linalg.eigvalsh(G.double().cpu())[0].clamp_min(0).sqrt().item()
    except torch.linalg.LinAlgError:
        return float("nan")


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Held-out NLL. Under DDP, each rank evaluates its DistributedSampler
    shard; the per-rank (loss-sum, token-count) pair is then all-reduced so
    every rank returns the same global weighted mean."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in dataloader:
        batch = batch_to_device(batch, device)
        tokens = count_tokens(batch)
        outputs = model(**batch)
        total_loss += float(outputs.loss.detach()) * tokens
        total_tokens += tokens
    model.train()
    # Pack into tensors so all_reduce_mean can do the global aggregation.
    loss_t = torch.tensor(total_loss, device=device, dtype=torch.float64)
    toks_t = torch.tensor(total_tokens, device=device, dtype=torch.float64)
    return all_reduce_mean(loss_t, toks_t)


def evaluate_rng_neutral(model, dataloader, device):
    """evaluate() with the torch CPU/CUDA RNG states restored afterwards. Each pass over a DataLoader draws its
    base seed from the global generator, so an EXTRA eval (weight-EMA / BEMA averaged copies) would otherwise
    shift the training stream's random draws and change the training trajectory."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = (torch.cuda.get_rng_state_all()
                if device.type == "cuda" and torch.cuda.is_available() else None)
    try:
        return evaluate(model, dataloader, device)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


class _Fp32Forward:
    """Run a block with every parameter and floating buffer of `model` in float32 and TF32 off,
    then restore each tensor's own dtype (bf16 -> fp32 -> bf16 is exact, fp32 adapters untouched).
    Parameter objects are kept (only .data changes), so optimizer references stay valid."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.dtypes = [(t, t.dtype) for t in list(self.model.parameters()) + list(self.model.buffers())
                       if t.is_floating_point()]
        for t, _ in self.dtypes:
            t.data = t.data.float()
        self.tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                     torch.get_float32_matmul_precision())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    def __exit__(self, *exc):
        for t, dt in self.dtypes:
            t.data = t.data.to(dt)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.tf32[:2]
        torch.set_float32_matmul_precision(self.tf32[2])


@torch.no_grad()
def per_example_losses(model, batches, fp32=False):
    """Mean token NLL of each held-out example (one doc per row under PadToMaxCollator).

    Used by --loss_delta_probe_batches: called before and after one optimizer step on the
    same fixed batches, so Δℓ_i = after_i - before_i is the realized per-example loss change of
    that step, and D = RMS_i Δℓ_i is its loss-sensitive magnitude (any optimizer).
    fp32=True runs the forward in float32 with TF32 off: in bf16, D barely moved across a 5x range of
    step size, consistent with per-example rounding noise from any nonzero weight change dominating it."""
    if fp32:
        with _Fp32Forward(model):
            return per_example_losses(model, batches)
    was_training = model.training
    model.eval()
    out = []
    for batch in batches:
        labels = batch["labels"]
        logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
        tgt = labels[:, 1:]
        for i in range(tgt.shape[0]):
            m = tgt[i] != -100
            if bool(m.any()):
                out.append(torch.nn.functional.cross_entropy(logits[i, :-1][m].float(), tgt[i][m]))
        del logits
    if was_training:
        model.train()
    return torch.stack(out) if out else torch.zeros(0, device=batches[0]["labels"].device)


def attach_heldout_factor_grads(model, optimizer, batch, device):
    """Attach token-weighted held-out gradients without changing the train step.

    The optimizer reads the transient gradients during its shadow diagnostic.
    Train gradients, model mode, and random-number-generator state are restored
    exactly before the optimizer step.
    """
    pairs = getattr(optimizer, "pairs", None)
    if not pairs:
        raise ValueError("held-out optimizer probe requires LoRA factor pairs")
    batches = [batch] if isinstance(batch, dict) else list(batch)
    heldout_batches = [batch_to_device(b, device) for b in batches]
    batch_tokens = [count_tokens(b) for b in heldout_batches]
    if not heldout_batches or any(n == 0 for n in batch_tokens):
        raise ValueError("held-out optimizer probe batch has no supervised tokens")
    total_tokens = sum(batch_tokens)
    saved_grads = [(A.grad.detach().clone(), B.grad.detach().clone())
                   for A, B in pairs]
    cpu_rng = torch.get_rng_state()
    cuda_rng = (torch.cuda.get_rng_state_all()
                if device.type == "cuda" and torch.cuda.is_available() else None)
    was_training = model.training
    try:
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        for heldout_batch, n_tokens in zip(heldout_batches, batch_tokens):
            weighted_loss = model(**heldout_batch).loss * (n_tokens / total_tokens)
            weighted_loss.backward()
        optimizer._heldout_factor_grads = [
            (A.grad.detach().float().clone(), B.grad.detach().float().clone())
            for A, B in pairs
        ]
    finally:
        optimizer.zero_grad(set_to_none=True)
        for (A, B), (gA, gB) in zip(pairs, saved_grads):
            A.grad = gA
            B.grad = gB
        model.train(was_training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


@torch.no_grad()
def measure_heldout_factor_directions(
    model, optimizer, batch, device, *, identity_scale=None,
):
    """Evaluate complete shadow factor steps on held-out probe batches.

    The optimizer has already applied the lagged direction.  Its heavy
    diagnostic retains the pre-step factors and the three candidate factor
    directions, so each candidate can be evaluated at the actual step size and
    the applied parameters can then be restored exactly.  A single batch dict
    remains accepted; an iterable is aggregated with the same token weighting
    as :func:`evaluate`.
    """
    pairs = getattr(optimizer, "pairs", None)
    directions = getattr(optimizer, "_last_cw_heldout_directions", None)
    if not pairs or directions is None or len(directions) != len(pairs):
        raise ValueError("held-out loss probe is missing complete shadow directions")
    batches = [batch] if isinstance(batch, dict) else list(batch)
    heldout_batches = [batch_to_device(b, device) for b in batches]
    batch_tokens = [count_tokens(b) for b in heldout_batches]
    if not heldout_batches or any(n == 0 for n in batch_tokens):
        raise ValueError("held-out loss probe batch has no supervised tokens")
    post_factors = [(A.detach().clone(), B.detach().clone()) for A, B in pairs]
    cpu_rng = torch.get_rng_state()
    cuda_rng = (torch.cuda.get_rng_state_all()
                if device.type == "cuda" and torch.cuda.is_available() else None)
    was_training = model.training

    direction_key_sets = [
        set(record) - {"A_pre", "B_pre"} for record in directions.values()
    ]
    if any(keys != direction_key_sets[0] for keys in direction_key_sets[1:]):
        raise ValueError("held-out shadow direction labels differ across pairs")
    preferred_order = (
        "lagged", "fresh", "identity",
        "small_slot_uncentered", "small_slot_centered",
    )
    direction_labels = [
        label for label in preferred_order if label in direction_key_sets[0]
    ]
    direction_labels.extend(sorted(direction_key_sets[0] - set(direction_labels)))
    labels = ["pre", *direction_labels]
    if identity_scale is not None:
        if not math.isfinite(identity_scale) or identity_scale <= 0:
            raise ValueError("identity_scale must be finite and positive")
        labels.append("identity_scaled")

    def set_factors(label):
        for i, (A, B) in enumerate(pairs):
            record = directions[i]
            A_pre = record["A_pre"].to(dtype=A.dtype, device=A.device)
            B_pre = record["B_pre"].to(dtype=B.dtype, device=B.device)
            if label == "pre":
                A.copy_(A_pre)
                B.copy_(B_pre)
            else:
                direction_label = "identity" if label == "identity_scaled" else label
                dA, dB = record[direction_label]
                scale = identity_scale if label == "identity_scaled" else 1.0
                A.copy_(A_pre + scale * dA.to(dtype=A.dtype, device=A.device))
                B.copy_(B_pre + scale * dB.to(dtype=B.dtype, device=B.device))

    losses = {}
    losses_by_batch = {}
    try:
        model.eval()
        for label in labels:
            set_factors(label)
            batch_losses = [float(model(**b).loss.detach()) for b in heldout_batches]
            losses_by_batch[label] = batch_losses
            losses[label] = sum(
                loss * n for loss, n in zip(batch_losses, batch_tokens)
            ) / sum(batch_tokens)
        set_factors("pre")
        repeated_pre_batch_losses = [
            float(model(**b).loss.detach()) for b in heldout_batches
        ]
        repeated_pre_loss = sum(
            loss * n for loss, n in zip(repeated_pre_batch_losses, batch_tokens)
        ) / sum(batch_tokens)
    finally:
        for (A, B), (A_post, B_post) in zip(pairs, post_factors):
            A.copy_(A_post)
            B.copy_(B_post)
        model.train(was_training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        optimizer._last_cw_heldout_directions = {}

    result = {f"heldout_loss_{label}": loss for label, loss in losses.items()}
    result["heldout_probe_batches"] = len(heldout_batches)
    result["heldout_loss_pre_repeat"] = repeated_pre_loss
    result["heldout_loss_pre_repeat_abs_diff"] = abs(
        repeated_pre_loss - losses["pre"])
    result.update({
        f"heldout_loss_change_{label}": losses[label] - losses["pre"]
        for label in labels if label != "pre"
    })
    result.update({
        f"heldout_loss_change_{label}_per_batch": [
            loss - pre_loss
            for loss, pre_loss in zip(
                losses_by_batch[label], losses_by_batch["pre"])
        ]
        for label in labels if label != "pre"
    })
    return result


def git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip()


def _optimizer_provenance_fields(
    *,
    optimizer_name: str,
    optimizer,
    semantic_revision: str | int,
    implementation_revision: str | int,
) -> dict:
    """Build the three optimizer config-event blocks from one snapshot."""
    config = optimizer_config_dict(optimizer)
    effective = optimizer_effective_config(optimizer)
    return {
        "optimizer_config": config,
        "optimizer_effective": effective,
        "optimizer_variant_semantics": (
            build_optimizer_variant_semantics_payload(
                optimizer=optimizer_name,
                optimizer_instance=optimizer,
                optimizer_config=config,
                optimizer_effective=effective,
                semantic_revision=semantic_revision,
                implementation_revision=implementation_revision,
            )
        ),
    }


def git_dirty_state() -> dict:
    """Record plain ``git status --short`` output as audit provenance."""
    try:
        result = subprocess.run(
            ["git", "status", "--short"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return {"git_dirty": None, "git_status": []}
    status = [line for line in result.stdout.splitlines() if line]
    return {"git_dirty": bool(status), "git_status": status}


def log_event(payload):
    """Emit JSON-line config/eval/train_step events. Rank-gated under DDP so
    only rank 0 writes — the on-disk log stays single-stream, matching
    single-GPU behavior."""
    if not is_main():
        return
    print(json.dumps(payload, sort_keys=True), flush=True)


def make_parser():
    parser = argparse.ArgumentParser(description="Lean LoRA optimizer training loop")
    parser.add_argument("--training_mode", choices=TRAINING_MODES, default="lora")
    parser.add_argument("--optimizer", choices=sorted(OPTIMIZER_CHOICES), default="adamw")
    parser.add_argument("--model_name", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--dataset_name", default="ise-uiuc/Magicoder-OSS-Instruct-75K-Instruction-Response")
    parser.add_argument("--dataset_config", default=None)
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--eval_file", default=None)
    parser.add_argument("--train_split", default="train")
    parser.add_argument("--eval_split", default="test")
    parser.add_argument("--max_train_samples", type=int, default=8000)
    parser.add_argument("--max_eval_samples", type=int, default=512)
    parser.add_argument("--eval_fraction", type=float, default=0.05)
    parser.add_argument("--data_dir", default=None, help="Pre-tokenized dataset dir (Arrow). Skips download + tokenization.")
    parser.add_argument(
        "--data_pipeline_version",
        choices=DATA_PIPELINE_VERSIONS,
        default="packed_v1.1",
        help="Data pipeline. 'packed_v1.1' (current default, 2026-05-14): "
             "same as packed_v1 but drops zero-supervision packed slots at "
             "pack time (slots whose labels are all -100 would produce NaN "
             "cross-entropy means and pollute Adam moments). 'packed_v1': "
             "train side packs tokenized docs into static seq_length slots "
             "with doc-aware SDPA mask + per-doc position_ids reset, eval "
             "pads each doc to seq_length; prompt-masked loss (labels=-100 "
             "on prompt). 'unpacked_v0': legacy DataCollatorForLanguageModeling "
             "path (dynamic shapes, no prompt mask, no doc-aware attention). "
             "All pre-2026-05-08 logs are unpacked_v0; runs 2026-05-08..14 "
             "are packed_v1; new runs default to packed_v1.1. Boundary "
             "recorded in cfg event so the loader can filter by version. "
             "See docs/notes/polar_product/data_pipeline_followups.md.",
    )
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument(
        "--allow_multi_epoch",
        action="store_true",
        help="Bypass the single-pass guard. Use only for explicit "
             "multi-epoch experiments (most optimizer comparisons should not).",
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=200,
        help="Eval cadence in steps. Project convention: ALWAYS 200, "
             "regardless of --max_steps. Long-horizon runs get more eval "
             "points, not coarser ones — keeps trajectory granularity "
             "consistent across horizons so the same step-2000 eval can "
             "be compared between runs of different total length.",
    )
    parser.add_argument(
        "--train_loss_every",
        type=int,
        default=10,
        help="Per-step train-loss logging cadence (steps). 0 disables. "
             "Each emit is a `train_step` JSONL event with a windowed mean "
             "of step_loss over the last train_loss_every steps. Cheaper "
             "than eval (no held-out forward), so the cadence can be much "
             "tighter — useful for spotting magnitude-rule effects on "
             "training dynamics that average out at eval cadence.",
    )
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Per-rank micro batch size. Under DDP, the global "
                             "effective batch is batch_size × grad_accum_steps × "
                             "world_size. Use --global_batch_size to derive this "
                             "automatically from a single number.")
    parser.add_argument("--grad_accum_steps", type=int, default=8,
                        help="Per-rank gradient-accumulation micro-steps. Under "
                             "DDP this is per-rank; see --global_batch_size.")
    parser.add_argument("--global_batch_size", type=int, default=None,
                        help="If set, derives per-rank --batch_size and "
                             "--grad_accum_steps so that batch_size × "
                             "grad_accum_steps × world_size == global_batch_size. "
                             "Per-rank batch_size keeps its CLI value (used as "
                             "the memory-fitting micro-batch); grad_accum_steps "
                             "is overridden to match. Errors if the global value "
                             "doesn't divide cleanly.")
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--lr_scheduler_type", default="constant",
                        help="An HF scheduler name (constant, linear, cosine, ...) or 'hold_power': "
                             "lr = peak for t < H = hold_frac*max_steps, then peak*(1-u)^decay_power, "
                             "u = (t-H)/(max_steps-H) (requires --hold_frac, --decay_power, warmup 0).")
    parser.add_argument("--hold_frac", type=float, default=None,
                        help="hold_power schedule only: fraction of max_steps held at the peak lr.")
    parser.add_argument("--decay_power", type=float, default=None,
                        help="hold_power schedule only: exponent p of the (1-u)^p decay after the hold.")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--svd_rank", type=int, default=None)
    parser.add_argument("--svd_niter", type=int, default=4,
                        help="Power iterations for randomized SVD (svd oracle modes). "
                             "Use -1 for exact economy SVD (slow).")
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument(
        "--lora_init_b",
        choices=LORA_INIT_B_CHOICES,
        default="zero",
        help=(
            "LoRA init scheme. 'zero' (default, PEFT standard): A Kaiming, B=0. "
            "'gaussian' (Init[B]): A=0, B~N(0,1/in_features). "
            "'symmetric' (Init[AB]): A keeps PEFT default; B sampled at A's std; "
            "PiSSA-style residual subtracts (alpha/r)*B0@A0 from base_layer so "
            "the merged weight at step 0 equals the pretrained weight."
        ),
    )
    parser.add_argument("--lora_init_a_scale", type=float, default=1.0,
                        help="Multiply every LoRA A at init by this (after --lora_init_b). With --lora_init_a_rule "
                             "balanced, it multiplies the balanced scale instead (k x c*).")
    parser.add_argument("--lora_init_a_rule", choices=["none", "balanced", "whitened"], default="none",
                        help="'balanced': scale A0 by c* = sqrt(lr / (scaling sigma^2 d_in sqrt(r))), which makes "
                             "||c A0||_F = ||B_1||_F after the first merged-Frobenius step from B = 0 "
                             "(utils.balanced_a_scale). 'whitened': A0 <- k c msign(A0 Q^1/2) Q^-1/2 with Q polon's "
                             "step-2 input metric and c the balanced scale, from a zeroth step on held-out batches "
                             "(lora_playground/init_whiten.py). Both need --cw_merged_fro, --lora_init_b zero, no "
                             "warmup.")
    parser.add_argument("--lora_init_a_whiten_norm", choices=["balanced", "peft"], default="balanced",
                        help="--lora_init_a_rule whitened: Frobenius norm of the shaped A0, the balanced scale or each "
                             "pair's PEFT init norm (times --lora_init_a_scale).")
    parser.add_argument("--lora_init_a_batches", type=int, default=8,
                        help="Held-out microbatches for --lora_init_a_rule whitened's zeroth step.")
    parser.add_argument("--target_modules", default="all-linear")
    parser.add_argument("--lora_layers", type=parse_lora_layers, default=None,
                        help="Comma list of transformer block indices to adapt (PEFT layers_to_transform), e.g. "
                             "'8,9,10,11,12,13,14,15'. Default: every block. Only for --training_mode lora.")
    parser.add_argument("--lora_plus_multiplier", type=float, default=1.0)
    parser.add_argument("--scaled_metric", action="store_true")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile_mode", default="default")
    parser.add_argument("--step_compile", action="store_true",
                        help="torch.compile the whole optimizer step (lora_playground.step_compile: "
                             "kl-diag-polar-lora, kl-lowrank-polar-lora, dimuon-lora); default off")
    parser.add_argument("--step_compile_mode", default=None,
                        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
                        help="torch.compile mode for --step_compile (unset: the original compiled step in torch's "
                             "default mode, no CUDA graphs). Set: kl-diag/kl-lowrank-polar-lora compile in this mode, "
                             "and reduce-overhead / max-autotune capture the whole normal step as one CUDA graph "
                             "(static-step mode: optimizer-diagnostics, dump and balance-capture steps and the "
                             "Nystrom refresh run eager; CurvatureWhitenLoRA.enable_step_compile); dimuon-lora traces "
                             "every shape group into ONE graph (whole_step=True), replayed as a CUDA graph under "
                             "reduce-overhead (lora_playground.step_compile._install_dimuon_whole)")
    parser.add_argument("--dimuon_stacked_state", action=argparse.BooleanOptionalAction, default=False,
                        help="dimuon-lora with --step_compile_mode set: parameters, grads and momenta as views into one "
                             "buffer per shape group, so the compiled step gathers and scatters nothing "
                             "(lora_playground.step_compile._DimuonStacks)")
    parser.add_argument("--dimuon_fused_step", action=argparse.BooleanOptionalAction, default=False,
                        help="dimuon-lora with --dimuon_stacked_state, --dimuon_msign gram and --msign_precision fp16k: "
                             "fused step passes (one momentum read for the update and next step's conditioner "
                             "energies; the update norm from r x r quantities; the output product adds into the "
                             "parameters), lora_playground.step_compile._dimuon_whole_fused")
    parser.add_argument("--optim_cuda_graph", action=argparse.BooleanOptionalAction, default=False,
                        help="with --step_compile_mode set (kl-lowrank/kl-diag-polar-lora with --cw_stacked_state, or "
                             "dimuon-lora with --dimuon_stacked_state): capture the steady-state compiled optimizer "
                             "step into one torch.cuda.CUDAGraph and replay it (no dynamo guards, no CUDA-graph-tree "
                             "bookkeeping, no per-kernel launches); compiled in Inductor's default mode. Refresh, "
                             "eager and first steps run ungraphed and the graph is re-captured after them. Default off")
    parser.add_argument("--dimuon_fused_v2", action=argparse.BooleanOptionalAction, default=False,
                        help="with --dimuon_fused_step: the two-pass fused step (inner = L m R never stored; pass 1 "
                             "reads G, M for its Gram, pass 2 re-reads them, writes M and adds the update into the "
                             "parameters), lora_playground.step_compile._dimuon_whole_fused_v2")
    parser.add_argument("--dimuon_fused_h2", default="",
                        help="with --dimuon_fused_v2, comma list: 'restart_h2' (msign's r-space restart products) "
                             "and/or 'norm_h2' (the update norm's Q W) as two fp16 tensor-core products on an fp16 "
                             "head / tail split of the fp32 operand (lora_playground.kernels.gram.bmm_h2) instead of "
                             "tf32x3 / two TF32 GEMMs; ~fp32 either way. Default none")
    parser.add_argument("--attn_implementation", default="sdpa",
                        choices=["eager", "sdpa", "flash_attention_2",
                                 "flash_attention_4", "auto"],
                        help="Attention kernel for the base model. Default "
                             "is `sdpa` because packed_v1's varlen path is "
                             "incompatible with flash_attention_2's cu_seqlens "
                             "shape contract; opt in to flash_attention_2 only "
                             "for unpacked_v0 runs. "
                             "flash_attention_2 matches Schulman/Biderman recipes "
                             "and is ~1.5-2x faster on Llama/Qwen than sdpa. "
                             "flash_attention_4 (CuTeDSL) targets Hopper (sm_90) "
                             "and Blackwell (sm_100+); requires transformers >=5 "
                             "and the flash-attn-4 package (or kernels-hub fallback). "
                             "'auto' picks FA4 on sm_90+, FA2 on sm_80, sdpa otherwise. "
                             "Falls back through FA2 then sdpa if the requested "
                             "backend is unavailable.")
    parser.add_argument("--use_liger", action="store_true",
                        help="Apply LinkedIn Liger Kernel patches (RMSNorm, MLP, "
                             "RoPE, fused cross-entropy) to the base model BEFORE "
                             "PEFT wrap. Reported 1.1-1.3x E2E speedup + 30%% "
                             "memory savings on Llama-3.x. Requires liger-kernel "
                             "package; family-dispatched from model_name.")
    parser.add_argument("--no_tf32", action="store_true")
    parser.add_argument("--profile_steps", type=int, default=0)
    parser.add_argument("--profile_dir", default="runs/profiles")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--fused_lora", default="off", choices=["off", "bf16", "fp32"],
                        help="Opt-in fused LoRA autograd Functions for Llama MLP "
                             "(gate/up/down) and attention (qkv, o), from "
                             "lorakit.layers.fused_lora. bf16: LoRA branch in the "
                             "activation dtype (Unsloth style); fp32: LoRA branch in "
                             "the adapter dtype (PEFT's precision). off: stock PEFT.")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--target_eval_loss", type=float, default=None)
    parser.add_argument(
        "--abort_on_nan_eval", action=argparse.BooleanOptionalAction,
        default=True,
        help="If True (default), terminate the run on the first eval where "
             "eval_loss is non-finite (NaN/Inf). Avoids burning GPU on dead "
             "runs that have gone permanently non-finite. Disable with "
             "--no-abort_on_nan_eval if you want to keep training through "
             "transient NaNs (e.g. debugging recovery dynamics).")
    parser.add_argument(
        "--abort_on_eval_loss_above", type=float, default=None,
        help="If set, terminate the run on the first eval where finite "
             "eval_loss exceeds this threshold. Catches catastrophic "
             "divergence that stays finite (e.g. loss explodes to 5+ without "
             "going NaN). Composes with --abort_on_nan_eval. Default: None "
             "(disabled). Pick a value well above the legitimate loss "
             "cluster to avoid aborting transiently-bad-but-recoverable runs.")
    parser.add_argument("--precond_gamma", type=float, default=0.5,
                        help="Fractional power for PSI-LoRA/KFAC-LoRA K-FAC scaling.")
    parser.add_argument("--precond_ema_beta", type=float, default=0.99,
                        help="EMA smoothing for PSI-LoRA/KFAC-LoRA K-FAC statistics.")
    parser.add_argument("--precond_delta", type=float, default=1e-6,
                        help="Damping floor for PSI-LoRA/KFAC-LoRA K-FAC statistics; for the "
                             "curvature-whiten family (kl-diag/kl-lowrank-polar-lora, ...) it is the "
                             "relative damping delta of the small-side inverse-sqrt and (unless "
                             "--rdinv_delta) of the P/Q diagonal metric.")
    parser.add_argument("--curvature_whitening", action="store_true",
                        help="Chord-tight: whiten by an EMA of the factor-gradient "
                             "second moment (BᵀHB) instead of the geometric Gram (BᵀB).")
    parser.add_argument("--curvature_beta", type=float, default=0.99,
                        help="EMA decay for the curvature whitening metric "
                             "(matches SOAP tuned β_shampoo=0.99). Curvature-whiten family: the "
                             "P/Q diagonal EMA, and on kl-lowrank-polar-lora also the Nystrom sketch, "
                             "the --cw_center_stats mean and the --head_block_base block EMA.")
    parser.add_argument("--precond_delta_relative", action="store_true",
                        help="σ_max-relative damping: replace absolute δ in "
                             "(S+δI)^{-1/2} with δ·σ_max(S). Currently honored "
                             "by the chord-tight family only. See "
                             "docs/notes/polar_product/init_damping_math.md §5.3.")
    parser.add_argument("--psi_inner_iters", type=int, default=1,
                        help="K, number of LoRSUM ALS iterations per PSI-LoRA step.")
    parser.add_argument("--psi_momentum", type=float, default=0.9,
                        help="α₁ momentum coefficient in PSI-LoRA Algorithm 3.")
    parser.add_argument("--psi_rho", type=float, default=0.01,
                        help="ρ proximal regularizer for PSI-LoRA F-LoRSUM.")
    parser.add_argument("--psi_momentum_rank", type=int, default=None,
                        help="Rank r_m for PSI-LoRA low-rank momentum (default: lora_r).")
    parser.add_argument("--muon_ns_steps", type=int, default=5,
                        help="Newton-Schulz iterations for Muon-family optimizers; 0 disables NS (Tier-2 sanity). "
                             "Curvature-whiten family: the msign iteration count (ns_steps; PolarExpress "
                             "steps under --polar_method polar_express).")
    parser.add_argument("--ns_form", type=str, default="gram",
                        choices=["rect", "gram", "gram-norestart"],
                        help="Newton-Schulz kernel form for the clean polar pipeline. "
                             "'gram' (default) uses _newton_schulz_gram_batched (Dao 2026 "
                             "Algorithm 3, fp16+restart at τ=2) — 21% step-wall reduction "
                             "vs rect k=3 at 8B/r=256, validated end-to-end. "
                             "'rect' is the legacy path (_newton_schulz_batched on (r,d)); "
                             "keep available for trajectory comparisons against pre-gram sweeps. "
                             "'gram-norestart' is gram without the restart hedge "
                             "(validated on Tier 1 + tight-damping corpus for "
                             "cubic Muon at NS=5 — see tests/test_ns_gram.py). Only "
                             "consulted by magnitude_rule=spectral_chord_tight_clean.")
    parser.add_argument("--galore_update_proj_gap", type=int, default=200,
                        help="Steps between GaLore projection updates.")
    parser.add_argument("--galore_scale", type=float, default=0.25,
                        help="GaLore update scale factor.")
    parser.add_argument("--log_basic_diagnostics", action=argparse.BooleanOptionalAction, default=True,
                        help="Cheap per-step probes: norms, sat_frac, cond(S_A), cond(S_B), "
                             "adam_gauge_residual, lambda_dir_gain, cross-coupling magnitudes; merged-Frobenius-rule "
                             "optimizers add `eff_lr` (||u||, ||step||, s, lr, eps_eff per module type). "
                             "~2%% wall. ON by default. Disable with --no-log_basic_diagnostics "
                             "for absolute throughput.")
    parser.add_argument("--log_heavy_diagnostics", action=argparse.BooleanOptionalAction, default=False,
                        help="Expensive probes: direct-SVD chord_slack cross-check, higham "
                             "accuracy reference (extra eigh), power-iter accuracy probes, "
                             "Picard contraction/oscillation. ~10x wall at r=64. OFF by "
                             "default; enable only for mechanism-investigation sweeps.")
    parser.add_argument("--merged_step_every", type=int, default=100,
                        help="Every N steps, log per-LoRA-pair ||B dA + dB A||_F / lr of the applied "
                             "step (event merged_step), measured from parameter deltas so it works "
                             "for any optimizer and includes any post-step rescale. 0 disables.")
    parser.add_argument("--balance_diagnostics_every", type=int, default=0,
                        help="Every N steps, log event `balance`: per-pair factor balance (Delta_1 = (AA^T)^1/2 - "
                             "(B^TB)^1/2), Gram alignment, per-direction step gains vs the optimizer's conditioners "
                             "(DiMuon / DimuonSplit / CurvatureWhitenLoRA family) and their rotation, summarized as "
                             "quantiles over pairs, medians per module type and a few named pairs "
                             "(lora_playground/balance_probe.py). 0 (default) disables; off-path untouched.")
    parser.add_argument("--factor_geom_log", action=argparse.BooleanOptionalAction, default=False,
                        help="With --merged_step_every, also log event factor_geom: per-pair stable rank of A and B, "
                             "balance residual, and the share of each factor step's energy in the factor's bottom r/2 "
                             "singular modes (optim_diagnostics.factor_update_geometry), with medians. Any optimizer.")
    parser.add_argument("--merged_step_spectrum", action=argparse.BooleanOptionalAction, default=False,
                        help="With --merged_step_every, also log event merged_spectrum: exact singular "
                             "values of each pair's first-order merged step (2r x 2r SVD via thin QR), "
                             "||U||_2/lr, srank(U), and factor norms.")
    parser.add_argument("--loss_delta_probe_batches", type=int, default=0,
                        help="If >0, at every --merged_step_every step, evaluate per-example held-out "
                             "loss on this many fixed eval batches before and after the optimizer step "
                             "and log event loss_delta (RMS and mean of Δℓ_i). 0 disables.")
    parser.add_argument("--gauge_log_out", type=str, default=None,
                        help="Diagnostic: every step, measure each LoRA pair's least-squares gauge component X of the "
                             "factor displacement and its accumulated drift (lora_playground.gauge_transport."
                             "TrainGaugeRecorder; also keeps raw vs gauge-transported momentum and r x r Gram trackers); "
                             "saved to this .npz at the end of training.")
    parser.add_argument("--gauge_score_K", type=int, default=0,
                        help="With --gauge_log_out: at the end, score raw vs transported trackers on this many fresh "
                             "training-batch gradients at the frozen final state (no optimizer step).")
    parser.add_argument("--freeze_lora_A", action=argparse.BooleanOptionalAction, default=False,
                        help="Diagnostic: restore every LoRA A to its pre-step value after each optimizer step, so only B "
                             "trains (A stays at init). Optimizer-agnostic; the optimizer still computes its A step and "
                             "state, which is discarded. Tests whether A's state drives the rate dependence of curvature.")
    parser.add_argument("--save_final_adapter", type=str, default=None,
                        help="Path (.safetensors) to write the final LoRA factors (<module>.A, <module>.B, raw, no alpha/r) "
                             "at the end of training. Default off.")
    parser.add_argument("--loss_delta_probe_fp32", action=argparse.BooleanOptionalAction, default=False,
                        help="Run the loss_delta probe forwards in float32 with TF32 off (weights restored to "
                             "their own dtypes after). A bf16 forward's per-example rounding noise (~2e-3) "
                             "swamps the step's loss change; see floor_rms in the loss_delta event.")
    parser.add_argument("--update_noise_draws", type=int, default=0,
                        help="Diagnostic exit mode (lora_playground/update_noise.py): reload --resume_from this many "
                             "times per variant, take one step on fresh microbatches, and report the between-draw "
                             "scatter of the merged step U_b = B0 dA + dB A0. 0 = off (normal training).")
    parser.add_argument("--update_noise_accum", type=str, default="4,1",
                        help="Comma list of grad_accum values (minibatch sizes) for --update_noise_draws.")
    parser.add_argument("--support_grad_microbatches", type=int, default=0,
                        help="Diagnostic exit mode (lora_playground/support_grad.py): at --resume_from, gradient and "
                             "gradient-noise energy projected onto each pair's LoRA support, from this many microbatches.")
    parser.add_argument("--support_grad_out", type=str, default=None,
                        help="JSON path for the per-pair --support_grad_microbatches results.")
    parser.add_argument("--activation_step_batches", type=int, default=0,
                        help="Diagnostic exit mode (lora_playground/activation_step.py): from --resume_from take one "
                             "step and report sqrt(E||U x||^2) per LoRA pair over this many held-out batches.")
    parser.add_argument("--random_init_base", action=argparse.BooleanOptionalAction, default=False,
                        help="Load --model_name's architecture but re-initialize the base weights from its config "
                             "(seed 0) instead of using the pretrained weights. For the shared-S* reduction study.")
    parser.add_argument("--random_init_overrides", type=str, default=None,
                        help="With --random_init_base: comma list of config overrides applied before re-initializing, "
                             "e.g. 'num_hidden_layers=2,hidden_size=256,intermediate_size=1024'.")
    parser.add_argument("--save_ema_adapter", type=str, default=None,
                        help="Path (.safetensors) for the averaged LoRA factors at the end of training, one file per "
                             "beta of --weight_ema_betas with '_b<beta>' inserted before the extension; same layout as "
                             "--save_final_adapter. The average is of A and B separately, so B_bar A_bar differs from "
                             "the average of B A by the covariance of the factor fluctuations (second order).")
    parser.add_argument("--weight_ema_betas", type=str, default=None,
                        help="Comma list of betas (lora_playground/weight_ema.py): keep a bias-corrected EMA of the "
                             "trainable parameters per beta from the first step of this run segment, and at every eval "
                             "also log event ema_eval with the eval loss at each average. Off when unset.")
    parser.add_argument("--bema", action=argparse.BooleanOptionalAction, default=False,
                        help="Keep an eval-only bias-corrected EMA (lora_playground/bema.py; Block & Zhang arXiv "
                             "2508.00180 Alg. 1) of the trainable parameters and at every eval log event ema_eval "
                             "with averager='bema' (beta null). Does not change training updates.")
    parser.add_argument("--bema_kappa", type=float, default=0.5, help="BEMA EMA power kappa (paper default 0.5).")
    parser.add_argument("--bema_eta", type=float, default=0.2,
                        help="BEMA bias-correction power eta (paper default 0.2); inf = plain EMA (alpha_t = 0).")
    parser.add_argument("--bema_gamma", type=float, default=1.0, help="BEMA multiplier gamma (paper default 1).")
    parser.add_argument("--bema_rho", type=float, default=10.0, help="BEMA lag rho (paper default 10).")
    parser.add_argument("--bema_burnin", type=int, default=0, help="BEMA burn-in tau in steps (paper default 0).")
    parser.add_argument("--bema_every", type=int, default=400,
                        help="BEMA update frequency phi in steps (paper default 400). Alg. 1 indexes alpha_t, beta_t "
                             "by the STEP t, so phi sets how far the EMA lags: with phi=1 the EMA tracks theta_t "
                             "closely and the alpha_t (theta_t - theta_0) term overshoots (measured: Llama-3.2-1B r256, "
                             "step 40, BEMA eval 1.12 vs live 0.58).")
    parser.add_argument("--save_adapter_steps", type=str, default=None,
                        help="Comma list of steps at which to write the live LoRA factors (same layout as "
                             "--save_final_adapter) to --save_adapter_dir/adapter_step<N>.safetensors.")
    parser.add_argument("--save_adapter_dir", type=str, default=None,
                        help="Directory for --save_adapter_steps (put it on ceph, outside --checkpoint_dir, which "
                             "a clean finish deletes).")
    parser.add_argument("--grad_proj_dump", type=str, default=None,
                        help="Diagnostic (lora_playground/grad_proj.py): directory for per-step projections P = G Q of "
                             "the optimizer-consumed (post-clip, pre-momentum) gradient of each side listed in "
                             "--grad_proj_basis, with ||G||_F^2 and the residual ||G - G Q Q^T||_F^2. Read-only: "
                             "parameters are bitwise those of the run without it.")
    parser.add_argument("--grad_proj_basis", type=str, default=None,
                        help="Torch file {'bases': {'<module>:<A|B>': Q (d x m, orthonormal, fp32)}} "
                             "(scripts/diag/make_grad_proj_basis.py). Rows as the optimizer orients them: A side "
                             "G = A.grad (r x d_in), B side G = B.grad^T (r x d_out).")
    parser.add_argument("--grad_proj_every", type=int, default=1,
                        help="Dump every K-th optimizer step (with --grad_proj_dump).")
    parser.add_argument("--grad_proj_flush_every", type=int, default=100,
                        help="Buffered steps per dump file (also flushed at every checkpoint save and at exit).")
    parser.add_argument("--activation_step_out", type=str, default=None,
                        help="JSON path for the per-pair --activation_step_batches results.")
    parser.add_argument("--update_noise_out", type=str, default=None,
                        help="JSON path for the per-pair --update_noise_draws results.")
    parser.add_argument("--valley_probe_draws", type=int, default=0,
                        help="Diagnostic exit mode (lora_playground/valley_probe.py): at --resume_from take this many "
                             "one-step draws and decompose the optimizer's factor step of one layer into the top-k "
                             "Gauss-Newton ('valley') directions and the rest ('river'). 0 = off.")
    parser.add_argument("--valley_probe_layer", type=int, default=8)
    parser.add_argument("--valley_probe_k", type=int, default=16)
    parser.add_argument("--valley_probe_lanczos", type=int, default=48)
    parser.add_argument("--valley_probe_ctx", type=int, default=16,
                        help="training sequences in the Gauss-Newton operator")
    parser.add_argument("--valley_probe_out", type=str, default=None)
    parser.add_argument("--branch_curv_draws", type=int, default=0,
                        help="Diagnostic exit mode (lora_playground/branch_curvature.py): at --resume_from take this many "
                             "one-step draws and report the Gauss-Newton curvature per unit squared norm of the "
                             "A-branch B dA and the B-branch dB A (mean step and noise parts, joint and per pair). 0 = off.")
    parser.add_argument("--branch_curv_ctx", type=int, default=16, help="training sequences in the GN quadratic form")
    parser.add_argument("--branch_curv_pair_noise", type=int, default=2,
                        help="draws whose noise part gets the per-pair curvature breakdown")
    parser.add_argument("--branch_curv_out", type=str, default=None)
    parser.add_argument("--branch_curv_est_out", type=str, default=None,
                        help="With --branch_curv_draws: instead of the exact JVP form, run the cheap estimators of "
                             "lora_playground/branch_curv_est.py (sampled-label per-sequence / micro-batch, curv_w's "
                             "KL-diag P x Q) on the same mean step and contexts, and write their raw samples here.")
    parser.add_argument("--branch_scalar_out", type=str, default=None,
                        help="With --branch_curv_draws (the pilot draws for the mean step): per-pair, per-branch scalar "
                             "sign-model parameters (slope mean/variance over training batches, GN curvature and "
                             "curvature cosine, DiMuon sign check, held-out line check); "
                             "lora_playground/branch_curvature.py branch_scalar. Writes JSON here.")
    parser.add_argument("--branch_scalar_p_out", type=str, default=None,
                        help="With --branch_curv_draws K: only the draw-Gram part of the scalar sign-model test "
                             "(branch_curvature.branch_draw_gram: per-pair p, m, leave-one-out cosines of the K "
                             "DiMuon branch steps). Writes JSON here.")
    parser.add_argument("--branch_scalar_pair_cross", type=int, default=0,
                        help="with --branch_scalar_p_out: draws whose per-pair A/B noise GN cross-cosine is measured")
    parser.add_argument("--branch_scalar_tokens", action="store_true",
                        help="with --branch_scalar_p_out: per-token decomposition of the A/B GN cross term "
                             "(token concentration; temperature and target-logprob output directions)")
    parser.add_argument("--branch_scalar_gn_gram", type=int, default=0,
                        help="with --branch_scalar_p_out: instead of the residual-curvature/cross readouts, the joint GN "
                             "and Euclidean Grams of both branch means and the residuals of this many draws")
    parser.add_argument("--product_line_out", type=str, default=None,
                        help="Diagnostic exit mode (lora_playground/product_line.py): at --resume_from, held-out loss "
                             "along the optimizer step for the factor update vs its linear (merged) part. JSON here.")
    parser.add_argument("--product_line_accum_big", type=int, default=64,
                        help="grad_accum of the large-batch step direction (the small one uses --grad_accum_steps)")
    parser.add_argument("--product_line_eval_seqs", type=int, default=64, help="held-out sequences per loss")
    parser.add_argument("--product_line_c", type=str, default="0,0.25,0.5,1,2,4,8,16,32",
                        help="step multiples c along the step")
    parser.add_argument("--product_line_fit_cmax", type=float, default=4.0,
                        help="largest c in the quadratic fit L(c)-L(0) = -a c + b c^2/2")
    parser.add_argument("--branch_scalar_batches", type=int, default=32, help="slope batches M (one draw each)")
    parser.add_argument("--branch_scalar_sign", type=int, default=32, help="further DiMuon draws K2 for the sign check")
    parser.add_argument("--branch_scalar_line_ctx", type=int, default=64, help="held-out eval sequences, line check")
    parser.add_argument("--branch_scalar_line_pairs", type=str, default=None,
                        help="comma list of pair-name substrings for the line check (default: one per module type)")
    parser.add_argument("--branch_curv_est_seq", type=int, default=64, help="per-sequence sampled-label passes")
    parser.add_argument("--branch_curv_est_micro", type=int, default=256, help="training micro-batches")
    parser.add_argument("--branch_curv_est_check", type=int, default=2, help="pairs re-measured with the exact form")
    parser.add_argument("--branch_curv_est_parts", type=str, default="seq,micro,kl",
                        help="comma list of seq (per-sequence sampled labels), micro (micro-batch sampled labels), "
                             "kl (curv_w's KL-diag P x Q), kfac (dense K-FAC input x output-gradient factors)")
    parser.add_argument("--assumption_probe_draws", type=int, default=0,
                        help="Diagnostic exit mode (lora_playground/assumption_probe.py): direct tests T1-T5 of the "
                             "assumptions of docs/notes/sstar_rank_invariance.md at --resume_from, this many draws. 0 = off.")
    parser.add_argument("--assumption_probe_out", type=str, default=None, help="JSON path for --assumption_probe_draws.")
    parser.add_argument("--assumption_probe_ema_adapter", type=str, default=None,
                        help="Replace the checkpoint's adapter weights by this --save_ema_adapter file (optimizer state "
                             "stays the checkpoint's).")
    parser.add_argument("--assumption_probe_accum", type=int, default=4, help="grad accum per draw (minibatch size).")
    parser.add_argument("--assumption_probe_t2", type=int, default=16,
                        help="Draws with directional derivatives (T2); needs draws >= 3x this.")
    parser.add_argument("--assumption_probe_half", type=int, default=0,
                        help="Of the T2 draws, the first this many also repeat at eps/2 (linearity check).")
    parser.add_argument("--assumption_probe_horizon", type=int, default=2000, help="T in S*T*m (T5).")
    parser.add_argument("--assumption_ema_mode", choices=["accum", "t2", "analyse", "check", "synbuf"], default=None,
                        help="Diagnostic exit mode (lora_playground/assumption_ema.py): 'accum' saves per-group sums of "
                             "--assumption_ema_group_size draws for each of --assumption_ema_groups; 't2' merges all "
                             "groups in --assumption_ema_dir and runs the directional-derivative pass; 'analyse' "
                             "merges without T2; 'check' compares the probe's draw against run_one_train_step.")
    parser.add_argument("--assumption_ema_seed_base", type=int, default=1000, help="Group g reseeds data with base+g.")
    parser.add_argument("--assumption_ema_synbuf_draws", type=int, default=256,
                        help="synbuf: draws with a synthetic momentum buffer (assumption_ema.synbuf).")
    parser.add_argument("--assumption_ema_split", type=int, default=None,
                        help="accum: split each group into this many sub-groups (own seed and file). Default: 4 when "
                             "no --assumption_probe_ema_adapter is given (the single-group iterate arm, for a jackknife "
                             "SE), else 1.")
    parser.add_argument("--assumption_ema_dir", type=str, default=None, help="Directory of group<g>.pt sums.")
    parser.add_argument("--assumption_ema_groups", type=str, default="0", help="Comma list of group ids (accum).")
    parser.add_argument("--assumption_ema_group_size", type=int, default=256, help="Draws per group (accum).")
    parser.add_argument("--assumption_ema_t2", type=int, default=24, help="Fresh T2 draws (t2).")
    parser.add_argument("--assumption_ema_out", type=str, default=None, help="JSON path (t2).")
    parser.add_argument("--optim_diagnostics_every", type=int, default=20,
                        help="Cadence (in optimizer steps) for both --log_basic_diagnostics and "
                             "--log_heavy_diagnostics.")
    parser.add_argument("--lowrank_track_dsharp", type=int, default=0,
                        help="Every N steps: directional sharpness of the APPLIED update Delta (all trainable params) on the next step's microbatches, lam_dir = 2[f(th+eps u) - f(th) - eps g.u]/eps^2, u = Delta/|Delta|, eps = |Delta| (and eps/2, and the central difference, as linearity checks); event 'dsharp' with eta_eff = |Delta| and eta_eff*lam_dir (lora_playground/dsharp.py). One forward+backward and four forwards (+eps, +eps/2, -eps, and a 1e-3 eps rounding-floor point, lam_floor) per measurement. Read-only (params, RNG, grads restored; data order unchanged). Default 0 = off.")
    parser.add_argument("--sharpness_every", type=int, default=0,
                        help="Diagnostic (lora_playground/precond_sharpness.py; DiMuon / PoLoRA / Nystrom PoLoRA): "
                             "every N steps log a precond_sharpness event: top eigenvalues of the step-scaled "
                             "preconditioned Gauss-Newton P^1/2 G P^1/2 (Dang et al. App. G) against the frozen "
                             "momentum recursion's threshold, and the critical step multiplier along the applied "
                             "update (Kalra et al.), on fixed held-out contexts. 0 = off. Training is unchanged "
                             "(parameters restored, RNG forked).")
    parser.add_argument("--sharpness_ctx", type=int, default=4, help="held-out sequences for --sharpness_every")
    parser.add_argument("--sharpness_lanczos", type=int, default=20, help="Lanczos iterations for --sharpness_every")
    parser.add_argument("--sharpness_topk", type=int, default=4, help="eigenvalues logged by --sharpness_every")
    parser.add_argument("--sharpness_damping", type=float, default=1e-3,
                        help="singular-value damping of the polar Jacobian, relative to sigma_max of each K q")
    parser.add_argument("--sharpness_jvp_factors", type=int, default=8,
                        help="factors checked closed-form P0 vs forward-mode AD through the implemented polar "
                             "(<= 0: all)")
    parser.add_argument(
        "--optim_heldout_probe",
        action="store_true",
        help="Diagnostic only: on the heavy-diagnostics cadence, evaluate each "
             "factorwise shadow direction against one disjoint eval-batch gradient.",
    )
    parser.add_argument(
        "--optim_heldout_probe_batches",
        type=int,
        default=1,
        help="Number of held-out batches over which to average the exact shadow "
             "loss (default: 1). The first batch also supplies the linear probe gradient.",
    )
    parser.add_argument(
        "--optim_heldout_probe_exit",
        action="store_true",
        help="Diagnostic only: exit immediately after writing the held-out shadow "
             "event, without scheduler, eval, or checkpoint work.",
    )
    parser.add_argument(
        "--optim_heldout_identity_scale",
        type=float,
        default=None,
        help="Diagnostic only: also evaluate the identity-slot shadow direction "
             "multiplied by this fixed scale. This does not alter the optimizer step.",
    )
    parser.add_argument(
        "--optim_small_slot_microbatch_probe",
        action="store_true",
        help="Diagnostic only: capture the existing training microbatch backwards "
             "and compare direct uncentered versus centered P_A/Q_B small-slot "
             "moments on the held-out factorwise shadow. No optimizer state is changed.",
    )
    parser.add_argument("--debug_higham_residual", action="store_true",
                        help="Debug-only: every higham `_spd_inv_half` call emits a JSONL "
                             "`higham_residual` event with ‖Z H Z − I‖_F per matrix and "
                             "presence of non-finite output. Used to diagnose higham failures "
                             "(NaN at high r, drift) post-mortem. Cheap (~5%% wall on diagnostic "
                             "cadence). Off by default.")
    parser.add_argument("--log_non_finite", action="store_true",
                        help="Emit per-step `non_finite_detected` (top-of-step "
                             "per-pair A/B/grad isfinite check) and "
                             "`non_finite_intermediate` (end-of-step chain "
                             "check across u_A/SA^{-1/2}/X_A/P_A/geo_A/dA/...) "
                             "events for the polar-product family. Identifies "
                             "WHICH pair / WHICH chain intermediate first goes "
                             "non-finite. ~10%% wall overhead at r=256 from "
                             "the ~448+~20*N isfinite kernel launches per step. "
                             "Default OFF; turn on for NaN-debugging runs.")
    parser.add_argument("--log_non_finite_start_step", type=int, default=1,
                        help="When --log_non_finite is enabled, skip its "
                             "isfinite scans before this optimizer step. "
                             "Useful for near-window NaN tracing without "
                             "paying diagnostic overhead for early steps. "
                             "Default 1 preserves existing behavior.")
    parser.add_argument("--debug_optimizer_state", action="store_true",
                        help="Emit verbose per-pair optimizer scalar telemetry "
                             "for the polar-product batched path. Debug-only; "
                             "one JSON event per shape group per selected step.")
    parser.add_argument("--debug_optimizer_state_every", type=int, default=1,
                        help="Step cadence for --debug_optimizer_state.")
    parser.add_argument("--debug_optimizer_state_start_step", type=int, default=1,
                        help="When --debug_optimizer_state is enabled, skip "
                             "verbose optimizer-state events before this "
                             "optimizer step. Default 1 preserves existing "
                             "behavior.")
    parser.add_argument("--debug_snapshot_dir", default=None,
                        help="Directory for optimizer non-finite .pt snapshots. "
                             "When set, the polar-product optimizer saves the "
                             "offending pair's tensors on a non-finite chain event.")
    parser.add_argument("--debug_snapshot_limit", type=int, default=8,
                        help="Maximum optimizer debug snapshots to write per run.")
    parser.add_argument("--debug_abort_on_non_finite", action="store_true",
                        help="After writing optimizer debug snapshots, raise on "
                             "the first non-finite optimizer intermediate instead "
                             "of continuing a dead run.")
    parser.add_argument("--basis_refresh_every", type=int, default=50,
                        help="kl-rotdiag-polar-lora: steps between eigenbasis refreshes of P, Q.")
    parser.add_argument("--dump_query_every", type=int, default=0,
                        help="kl-rotdiag-polar-lora diagnostic: save A, B, M, Z = Q^-1 M every N steps.")
    parser.add_argument("--dump_query_dir", default=None)
    parser.add_argument("--dump_query_pairs", default=None,
                        help="comma list of LoRA pair indices (--dump_query_every / --dump_stream_dir)")
    parser.add_argument("--dump_stream_dir", default=None,
                        help="kl-rotdiag-polar-lora / kl-lowrank-polar-lora diagnostic: every step, save the "
                             "curvature-EMA update inputs (g_A, g_B, C_B^-1, C_A^-1) for --dump_query_pairs "
                             "(rotdiag also saves factors and momenta).")
    parser.add_argument("--basis_rank_k", type=int, default=0,
                        help="kl-rotdiag-polar-lora: truncate the dense metric to diagonal + rank k "
                             "at each basis refresh (0 = no truncation).")
    parser.add_argument("--basis_max_dim", type=int, default=None,
                        help="kl-rotdiag-polar-lora: sides wider than this stay diagonal (default: rotate all).")
    parser.add_argument("--basis_min_dim", type=int, default=None,
                        help="kl-rotdiag-polar-lora: sides narrower than this stay diagonal (default: rotate all).")
    parser.add_argument("--lowrank_rank", type=int, default=None,
                        help="kl-lowrank-polar-lora: rank k of the metric's low-rank part per side "
                             "(default: the LoRA rank r, which makes the compact state AdamW-sized).")
    parser.add_argument("--lowrank_oversample", type=int, default=64,
                        help="kl-lowrank-polar-lora: extra Nyström probe columns (l = k + p).")
    parser.add_argument("--lowrank_sketch_stride", type=int, default=1,
                        help="kl-lowrank-polar-lora: update the Nyström sketch only on steps t with t %% s == 0, "
                             "at decay curvature_beta^s and weight 1 - curvature_beta^s (same EMA horizon); the "
                             "diagonal Q/P EMA still updates every step. 1 (default) = every step.")
    parser.add_argument("--lowrank_diag_mm", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora: learn a d-side diagonal multiplier (the step's diagonal is the "
                             "damped diagonal times it) by one majorize-minimize step per refresh, scored with the "
                             "sketch's fresh probe columns; the refresh then keeps the k largest eigenvalues "
                             "(optim_config.lowrank_diag_mm). Default off.")
    parser.add_argument("--lowrank_diag_mm_gamma", type=float, default=0.9,
                        help="kl-lowrank-polar-lora --lowrank_diag_mm: averaging weight of the majorizer coefficients "
                             "over refreshes (0 = plain MM).")
    parser.add_argument("--lowrank_dense_ref", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora, diagnostic reference: apply the DENSE d-side metric (a dense fp32 "
                             "EMA of the rows the sketch consumes, same decay / stride; one eigh per side per "
                             "refresh) in place of the diagonal + rank-k part. Seeded from the polon metric when "
                             "resumed from a checkpoint without it. State is 2 d x d fp32 per side: run it without "
                             "--checkpoint_dir. Default off.")
    parser.add_argument("--lowrank_dense_shadow", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora --lowrank_dense_ref: diagnostic. Keep a second unread low-rank "
                             "shadow (polon + the MM diagonal, gamma = --lowrank_diag_mm_gamma) beside polon's own "
                             "unread sketch and log one 'dense_shadow' event per refresh round: J_T,w (and the "
                             "T-cosine on the stored momentum) of polon / polon+MM / diagonal against the run's "
                             "dense metric, per side and as per-width medians. Does not change the trajectory; the "
                             "shadow is not checkpointed. Default off.")
    parser.add_argument("--lowrank_forward_est", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora diagnostic (plain, --lowrank_diag_mm, or --lowrank_dense_ref): "
                             "between refreshes accumulate, from each sketch update's rows and the previous update's, "
                             "the unbiased forward estimate of the deployed d-side metric's T-weighted step error "
                             "against the population metric, and of re-weightings on its basis (level x1/2, x2, K "
                             "shrunk, half rank, diagonal); one 'forward_est' event per refresh round. Does not "
                             "change the trajectory; eager optimizer step only. Default off.")
    parser.add_argument("--lowrank_level_fit", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora: deploy each refresh's (U, K) with the level of the complement "
                             "fitted on the closing interval from products of consecutive sketch updates off the "
                             "deployed basis (--lowrank_level_rule; level 1 when the statistics do not determine "
                             "it); applied as K <- K / level. Default off.")
    parser.add_argument("--lowrank_diag_fit", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora with --lowrank_level_fit --lowrank_select top: the d-side diagonal "
                             "becomes D0 exp(theta d1), d1 = the centred log leftover variance of each refresh's fit, "
                             "theta one scalar per side chosen at each refresh by the forward estimate (the closing "
                             "interval's rows, kept in host memory) of the rank part refit at theta from the sketch "
                             "as it stood at the previous refresh, with held-out acceptance. Eager optimizer step "
                             "only. Default off.")
    parser.add_argument("--lowrank_level_rule", choices=["r1p", "ls", "kl", "klf"], default="r1p",
                        help="kl-lowrank-polar-lora --lowrank_level_fit: 'r1p' (default) = the two-atom cone "
                             "w P + kappa U K^-1 U^T fitted jointly (2 x 2 normal equations), level kappa / w; "
                             "'ls' = one parameter with K frozen, w = (a - e) / b (not scale closed; comparison); "
                             "'kl' = the linear (KL) criterion's level, the mean of the complement "
                             "tr(P C) / (d - k), in-sample at each refresh, with the Ritz pairs selected by KL mass "
                             "at that level (needs --lowrank_select kl); 'klf' = the same, the level then "
                             "re-estimated from the sketch updates after the refresh.")
    parser.add_argument("--lowrank_track", choices=["off", "oi"], default="off",
                        help="kl-lowrank-polar-lora: 'oi' = after polon's first refresh at a step >= 64, replace the "
                             "sketch and its refreshes by the linear criterion's per-update rule (one "
                             "orthogonal-iteration step of U, running-average K at the pre-update basis, "
                             "trace-conserving level of the complement). Eager optimizer step only. Default off.")
    parser.add_argument("--lowrank_track_diag", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora --lowrank_track oi: also move the d-side diagonal per update by "
                             "the criterion's condition (Y M)_jj = 1, step in log D divided by the diagonal of its "
                             "curvature, with the derived stability guard. Default off.")
    parser.add_argument("--lowrank_track_floor", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora --lowrank_track oi: the constrained family K_i >= level: after "
                             "each update the weights below the level are pooled into it (the criterion's exact "
                             "constrained minimizer at the tracked basis). Default off.")
    parser.add_argument("--lowrank_track_u_dtype", choices=("fp32", "bf16", "int8", "int4sr"), default="fp32",
                        help="kl-lowrank-polar-lora --lowrank_track oi: storage dtype of the tracked directions U "
                             "(reads dequantize to fp32; the update is computed in fp32 and rounded once). int8: "
                             "per-64-row-block absmax scales, round to nearest; int4sr: 4-bit (2 per int8), "
                             "per-64-row-block scales, stochastic rounding seeded by (step, store). Default fp32.")
    parser.add_argument("--lowrank_track_orth", choices=("cholqr2", "ns1", "gramns"), default="cholqr2",
                        help="kl-lowrank-polar-lora --lowrank_track oi: orthonormalization of the per-update "
                             "directions X: cholqr2 (Q of QR, two Cholesky-QR passes, host syncs), ns1 (one "
                             "Newton-Schulz step X (3I - XᵀX) / 2, fp32, no sync) or gramns (polar factor "
                             "X (XᵀX)^-1/2 by iterated Gram Newton-Schulz, fp32, no sync). Default cholqr2.")
    parser.add_argument("--lowrank_track_rebase", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora --lowrank_track oi: re-express the tracked (U, K, level) in each "
                             "block's diagonal before the update (U <- orth(S U), Rayleigh quotients and the trace "
                             "identity on S N S, s = (D_old / D_new)^1/2). Default off.")
    parser.add_argument("--lowrank_track_level_one", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora --lowrank_track oi: deploy the tracked K at level 1 (I + U (K - I) "
                             "Uᵀ in the unit-diagonal coordinates, polon's complement level) instead of K / level; "
                             "the tracked state and its updates are unchanged. Not with --lowrank_track_diag or "
                             "--lowrank_level_fit. Default off.")
    parser.add_argument("--lowrank_track_diag_widths", default="",
                        help="DIAGNOSTIC ONLY (a per-module rule is banned as a design; this attributes an effect "
                             "to a side width). kl-lowrank-polar-lora --lowrank_track oi --lowrank_track_diag: comma "
                             "list of d-side widths d; the phi rule (diagonal D-step, no rebase) runs only on sides "
                             "of those widths, every other side runs the cand rule (polon's diagonal with rebase), "
                             "as in a pure --lowrank_track_rebase run. Not with --lowrank_track_shadow. Default '' "
                             "(off).")
    parser.add_argument("--lowrank_track_diag_widths_except", default="",
                        help="DIAGNOSTIC ONLY (see --lowrank_track_diag_widths): the complement, phi on every side "
                             "except those of the listed widths, which run the cand rule. Default '' (off).")
    parser.add_argument("--lowrank_track_diag_modules", default="",
                        help="DIAGNOSTIC ONLY (a per-module rule is banned as a design; this attributes an effect "
                             "to a module family). kl-lowrank-polar-lora --lowrank_track oi --lowrank_track_diag: comma "
                             "list of leaf module names (e.g. q_proj,k_proj,v_proj,o_proj); the phi rule runs on both "
                             "sides of every pair of those modules, the cand rule (polon's diagonal with rebase) on "
                             "both sides of every other pair. Not with --lowrank_track_diag_widths[_except] or "
                             "--lowrank_track_shadow. Default '' (off).")
    parser.add_argument("--lowrank_track_diag_modules_except", default="",
                        help="DIAGNOSTIC ONLY (see --lowrank_track_diag_modules): the complement, phi on every pair "
                             "except those of the listed modules, which run the cand rule. Default '' (off).")
    parser.add_argument("--lowrank_track_cand_u_dtype", choices=("", "fp32", "bf16"), default="",
                        help="DIAGNOSTIC ONLY, with --lowrank_track_diag_widths[_except] / _modules[_except]: the "
                             "cand stores' tracked-U storage dtype ('' = --lowrank_track_u_dtype), so each rule's "
                             "stores match its pure reference run. Default ''.")
    parser.add_argument("--lowrank_track_shadow", choices=("off", "cand", "phi"), default="off",
                        help="kl-lowrank-polar-lora --lowrank_track oi --lowrank_track_start first: a second tracker "
                             "state per side updated from the same blocks by another d-side rule (cand = floor + "
                             "rebase, phi = floor + diag), committed after the step and never read by it; its "
                             "prequential criterion is logged in track_oi with a shadow_ prefix. Default off.")
    parser.add_argument("--lowrank_track_descent", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora --lowrank_track oi --lowrank_track_log_every N: log per side "
                             "descent_cos = mean over updates of -<G_next, W>/(||G_next|| ||W||), W the d-side update "
                             "direction of the main rule (the applied one), of the shadow rule (the same function of "
                             "its state) and of the raw momentum (descent_cos_raw), G_next the next update's gradient. "
                             "Read-only. Default off.")
    parser.add_argument("--lowrank_track_dense_cos", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora --lowrank_track oi --lowrank_track_descent with a "
                             "--lowrank_track_shadow: keep lowrank_dense_ref's dense d-side metric on the same rows "
                             "(--lowrank_dense_damping sets its delta, default polon's) and log per side dense_cos / "
                             "shadow_dense_cos / raw_dense_cos (Frobenius cosine of each direction with the dense "
                             "metric's) and the same in the Td-weighted inner product (dense_cosT ...). Read-only; "
                             "not resumable. Default off.")
    parser.add_argument("--lowrank_track_energy", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora --lowrank_track oi --lowrank_track_descent with a "
                             "--lowrank_track_shadow: log per side, for the main / shadow / raw d-side directions, "
                             "the energy fraction in the tracked span (energy_span, energy_span_shU, energy_span_w), "
                             "the curvature-weighted cost against the main model (energy_costN) and, with "
                             "--lowrank_track_dense_cos, the dense average (energy_costT), and the energy in the "
                             "top 1%% / 10%% coordinates by the main rule's kappa (energy_top1 / energy_top10). "
                             "Read-only. Default off.")
    parser.add_argument("--lowrank_track_start", choices=["sketch", "first"], default="sketch",
                        help="kl-lowrank-polar-lora --lowrank_track oi: 'sketch' (default) = hand over from polon's "
                             "first refresh at a step >= 64; 'first' = start at the first sketch update from the "
                             "flat prior (no sketch, no refresh at all).")
    parser.add_argument("--lowrank_track_log_every", type=int, default=0,
                        help="kl-lowrank-polar-lora --lowrank_track oi: emit a 'track_oi' event every N steps "
                             "(level, held-out scale, selection scan per side). 0 = off.")
    parser.add_argument("--lowrank_level_scale", type=float, default=1.0,
                        help="DIAGNOSTIC (not a rule): multiply the level deployed by --lowrank_level_rule kl by "
                             "this constant. Default 1.")
    parser.add_argument("--lowrank_select", choices=["kl", "top"], default="kl",
                        help="kl-lowrank-polar-lora: which k Ritz pairs a refresh keeps: 'kl' (largest KL mass "
                             "λ - 1 - log λ; default) or 'top' (largest λ).")
    parser.add_argument("--lowrank_dense_damping", type=float, default=None,
                        help="kl-lowrank-polar-lora --lowrank_dense_ref: relative damping δ of the dense metric "
                             "(Td / max diag + δ I). Default: --precond_delta, as the low-rank path.")
    parser.add_argument("--lowrank_damping_ref", choices=("max", "mean"), default="max",
                        help="kl-lowrank-polar-lora (low-rank path, not --lowrank_dense_ref): what the d-side damping "
                             "is relative to. max (default): polon's D = q / max q + δ, δ = --precond_delta. mean: the "
                             "closed form M0 + δ_eff I of --lowrank_floor_ref lambda_max (M0 = D0^1/2 R̂ D0^1/2, "
                             "D0 = q / max q at the refresh) with δ_eff = c · mean(q) / max(q), c = --lowrank_damping, "
                             "per member at each refresh and in the live D_t = q / max q + δ_eff until the next "
                             "(before the first: c · mean q / max q). At R̂ = R it is --lowrank_dense_ref "
                             "--lowrank_dense_damping_ref mean --lowrank_dense_damping c's metric (T + θ I) / τ, "
                             "θ = c · tr(T) / d.")
    parser.add_argument("--lowrank_damping", type=float, default=None,
                        help="kl-lowrank-polar-lora --lowrank_damping_ref mean: c > 0 (required there, refused "
                             "otherwise).")
    parser.add_argument("--lowrank_fa_tail", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora --lowrank_damping_ref mean: estimate the same target T + θ I as a "
                             "diagonal tail Ψ (the sketch whitener, floored at θ) plus the rank-k head, with one "
                             "factor-analysis step per refresh: head = polon's KL-selected refresh of "
                             "Ψ^-1/2 (T + θ I) Ψ^-1/2, then Ψ <- max(diag T + θ - diag(head), θ) "
                             "(results/polon_fa_tail/DESIGN.md). Default off (polon's mean mode, bitwise).")
    parser.add_argument("--lowrank_dense_damping_ref", choices=("max", "mean", "trace"), default="max",
                        help="kl-lowrank-polar-lora --lowrank_dense_ref: what the damping c = --lowrank_dense_damping "
                             "is relative to. max (default): δ = c, metric Td / max diag Td + c I. trace: as mean with θ = "
                             "c · tr(Td) (θ / (tr Td / d) = c · d, e.g. c = 1 / n_eff). mean: per side "
                             "δ_eff = c · mean(diag Td) / max(diag Td), i.e. absolute damping θ = c · tr(Td) / d, "
                             "computed at each refresh from that refresh's Td and used for both C = D_r^-1/2 "
                             "(Td / τ + δ_eff I) D_r^-1/2 (D_r = diag Td / τ + δ_eff, τ = max diag Td) and the live "
                             "D_t = q / max q + δ_eff until the next refresh (before the first: c · mean q / max q). "
                             "Applied metric (p = 1): Q̂ = D_t^1/2 C D_t^1/2, = (Td + θ I) / τ at D_t = D_r.")
    parser.add_argument("--lowrank_dense_power", type=float, default=1.0,
                        help="kl-lowrank-polar-lora --lowrank_dense_ref: power p > 0 of the D_t-whitened dense metric "
                             "C: the step applies S = D_t^-1/2 C^-p/2, so S Sᵀ = D_t^-1/2 C^-p D_t^-1/2 (realized "
                             "metric D_t^1/2 C^p D_t^1/2). Default 1 (the dense metric itself).")
    parser.add_argument("--lowrank_core_only", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora: at each refresh keep only the projection of the sketch's U block "
                             "onto span(U) (the k x k core Uᵀ Σ_w U), dropping the out-of-span part that rotates U; "
                             "the Gaussian columns are kept (optim_config.lowrank_core_only).")
    parser.add_argument("--lowrank_share", choices=("off", "basis", "basis_resid"), default="off",
                        help="kl-lowrank-polar-lora: share U across the A sides reading one input (q/k/v, gate/up of a "
                             "layer); basis_resid also shares the sketch residual on U (optim_config.lowrank_share).")
    parser.add_argument("--lowrank_off_sides", default="",
                        help="kl-lowrank-polar-lora ablation: comma list of <module>.<A|B> sides whose rank-k correction "
                             "is reset to the identity after every refresh (optim_config.lowrank_off_sides).")
    parser.add_argument("--lowrank_probe", choices=("gauss", "rademacher"), default="gauss",
                        help="kl-lowrank-polar-lora: the sketch probe's random columns G: unit Gaussian (held "
                             "between steps) or ±1/√d Rademacher from an integer hash, formed in the step "
                             "(optim_config.lowrank_probe).")
    parser.add_argument("--lowrank_u_bits", type=int, choices=(8, 4), default=8,
                        help="kl-lowrank-polar-lora, --lowrank_state compact: bits per stored U entry; 4 = packed "
                             "int4 + one Björck step per dequantization (optim_config.lowrank_u_bits).")
    parser.add_argument("--lowrank_ny_store", choices=("dense", "resid8", "resid4"), default="dense",
                        help="kl-lowrank-polar-lora, --lowrank_state compact: sketch storage; resid8 = fp32 core UᵀNy "
                             "+ int8 residual (optim_config.lowrank_ny_store).")
    parser.add_argument("--lowrank_stagger", type=int, default=1,
                        help="kl-lowrank-polar-lora: refresh pairs in this many phases across each refresh "
                             "period (1 = all pairs at once).")
    parser.add_argument("--lowrank_refresh_warmup", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora: also refresh the rank-k part at steps 1, 2, 4, ... before the "
                             "first periodic refresh (default off = K = I until step lowrank_refresh_every).")
    parser.add_argument("--lowrank_innovation", choices=["off", "current", "previous"], default="off",
                        help="kl-lowrank-polar-lora: add the newest rank-r EMA sample to the step's metric "
                             "exactly (current), or last step's sample (previous, control). "
                             "--lowrank_rank 0 makes the history the diagonal alone.")
    parser.add_argument("--lowrank_state", choices=["fp32", "compact"], default="compact",
                        help="kl-lowrank-polar-lora: 'compact' stores U in int8 (64-row block scales) "
                             "and regenerates the probe columns instead of storing them.")
    parser.add_argument("--lowrank_live_spectrum", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora: keep K = diag(Uᵀ R U) live (EMA) between refreshes.")
    parser.add_argument("--cw_center_stats", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-coupled curvature-whiten family (kl-diag/kl-lowrank-polar-lora): feed "
                             "(g - EMA mean of g, decay curvature_beta, bias-corrected) instead of g into "
                             "the curvature statistics (diagonal Q/P and the rank-k sketch). Update direction unchanged.")
    parser.add_argument("--lowrank_refresh_every", type=int, default=None,
                        help="kl-lowrank-polar-lora: steps between re-estimates of U, K (the rank-k "
                             "metric's refresh cadence; --precond_refresh_every does not affect it). Default 200, "
                             "or from --lowrank_refresh_every_frac (resolved before the config event).")
    parser.add_argument("--lowrank_refresh_every_frac", type=_float_or_none, default=None,
                        help="kl-lowrank-polar-lora: horizon-relative refresh cadence F, refresh every "
                             "max(1, round(F * max_steps)) steps; mutually exclusive with an explicit "
                             "--lowrank_refresh_every. 'none' (default) = off.")
    parser.add_argument("--basis_nystrom_whiten", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-rotdiag-polar-lora: run the Nyström sketch in coordinates whitened by the "
                             "exact diagonal at the last refresh.")
    parser.add_argument("--basis_nystrom_cols", type=int, default=0,
                        help="kl-rotdiag-polar-lora: replace the dense EMA by a warm re-seeded Nyström "
                             "sketch with l probe columns plus the exact diagonal (0 = off).")
    parser.add_argument("--basis_sketch_rows", type=int, default=0,
                        help="kl-rotdiag-polar-lora: replace the dense EMA by an l-row frequent-directions "
                             "sketch plus its exact diagonal (0 = dense EMA).")
    parser.add_argument("--basis_share", default=None, choices=["input_streams"],
                        help="kl-rotdiag-polar-lora: one dense basis per (layer, input stream) shared by "
                             "the A sides of q/k/v and of gate/up; every other side stays diagonal.")
    parser.add_argument("--basis_split_k", type=int, default=0,
                        help="kl-rotdiag-polar-lora: keep the top-k eigendirections of each rotated side as a "
                             "head, flatten the tail's diagonal to its mean, and take msign of head and tail "
                             "separately (0 = off).")
    parser.add_argument("--basis_freeze_spectrum", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-rotdiag-polar-lora: hold each rotated side's whole metric fixed between "
                             "basis refreshes (spectrum = eigenvalues at the refresh).")
    parser.add_argument("--precond_refresh_every", type=int, default=1,
                        help="K-step cadence for refreshing the per-pair Gram-preconditioner cache "
                             "(adam-scaled-lora, adam-lin-lora, adam-lin-core-lora, "
                             "adam-polar-product-lora, adamuon-polar-product-lora). K=1 reproduces "
                             "the original per-step behavior; K>1 reuses the cached preconditioner "
                             "for K-1 steps after each refresh, trading a small amount of staleness "
                             "for a large step-time speedup at high LoRA rank. "
                             "NO EFFECT on the curvature-whiten family (kl-diag-*, kl-shampoo-*, "
                             "diag-shampoo-*, curvature-whiten-*) UNLESS --precond_method=eigh: "
                             "there it is only the QR-eigenbasis refresh cadence, and the production "
                             "'gram_ns' path (like 'higham') rebuilds S^{-1/2} from the current Gram "
                             "every step, so K is inert. Do not read K>1 in one of those configs as "
                             "meaning the run used a stale preconditioner.")
    parser.add_argument("--precond_method", choices=["eigh", "higham", "gram_ns"], default=None,
                        help="Method for computing S^{-1/2} in the curvature/polar-product optimizers. "
                             "DEFAULT None = use each optimizer family's own default (curvature-whiten → "
                             "'eigh' QR eigenbasis; polar-product → 'higham' Newton-Schulz). Set explicitly "
                             "to override: 'higham' = coupled Iannazzo NS (matmul-only, avoids the eigh "
                             "kernel-launch storm at high rank); 'gram_ns' = Polar-Express Gram NS "
                             "(curvature-whiten only — eigh-free, fresh every step, no stale eigenbasis; "
                             "see docs/notes/inverse_sqrt_variant_plan.md); 'eigh' = reference eigendecomp. "
                             "Passing it explicitly for curvature-whiten now reaches the optimizer (it used "
                             "to be silently dropped by the spec skip).")
    parser.add_argument("--higham_iters", type=int, default=10,
                        help="Newton-Schulz iterations when --precond_method=higham, and the "
                             "Gram-NS iteration count (gram_ns_inv_sqrt nsteps) when "
                             "--precond_method=gram_ns (the curvature-whiten production path). "
                             "10 is needed for κ ≈ 200 (the worst case observed for SB "
                             "during training); 5 is fine on well-conditioned SA only.")
    parser.add_argument("--higham_compute_dtype", choices=["fp32", "fp16"],
                        default="fp32",
                        help="Inner-iteration dtype for Higham. fp32 is the validated "
                             "default; fp16 runs n_iters-1 iters on tensor cores and "
                             "polishes with 1 fp32 iter (variant B from "
                             "`scripts/bench/bench_higham_variants.py`). At r=256 on "
                             "Blackwell this gives 2.16× kernel speedup with ~1e-2 "
                             "rel-err vs fp32 at production cond ranges. Not worth it "
                             "at r ≤ 64 (cast overhead exceeds matmul win).")
    parser.add_argument("--picard_alpha", type=float, default=1.0,
                        help="Damping on the Picard cross-coupling correction in "
                             "AdamPolarProductLoRA (only takes effect when picard_iters > 1). "
                             "α=1 standard Picard; α=0 zeros the cross-term; intermediate "
                             "values continuously interpolate between block-diagonal and "
                             "joint-NE targets.")
    parser.add_argument("--htmuon_p", type=float, default=None,
                        help="HTMuon σ → σ^p sub-mode of "
                             "adam-polar-product-lora-coupled-spectral-chord-tight-clean. "
                             "When set ∈ (0, 1], the polar output is left-multiplied by "
                             "(X X^T)^(p/2) so the singular-value transfer becomes σ → σ^p "
                             "instead of σ → 1. Use power-of-two reciprocals (0.5, 0.25, "
                             "0.125, 0.0625) for exact iterated-sqrt landing. None disables "
                             "the path (bit-identical to clean NS5).")
    parser.add_argument("--picard_iters_override", type=int, default=None,
                        help="Override picard_iters for AdamPolarProductLoRA "
                             "(adam-polar-product-lora-coupled). Default uses the "
                             "factory's hardcoded value (3 for coupled).")
    parser.add_argument("--cw_picard_iters", type=int, default=1,
                        help="Picard block-coordinate depth for the CurvatureWhitenLoRA "
                             "kl family (kl-shampoo[-polar]-lora, kl-diag[-polar]-lora). "
                             "k=1 (default) is the single-block step; k>=2 adds the "
                             "diagonal cross-coupling correction (kl_shampoo_polar_"
                             "derivation.md section Cross-coupling).")
    parser.add_argument("--rdinv_variant", choices=["A", "B", "VN"], default="A",
                        help="Reference scale for the relative-damping floor in the "
                             "CurvatureWhitenLoRA large-side diagonal metric (_rdinv). "
                             "'A' (default) = own op-norm (x/x_max+δ)^{-1/2}, the shipped "
                             "paper protagonist; 'B' = raw/unbiased KL gauge "
                             "(x+δ·x_max)^{-1/2} (same op-norm floor); 'VN' = von Neumann / "
                             "matrix Adafactor (x+δ·Tr(partner))^{-1/2}, trace-scaled. "
                             "δ is op-norm-relative for A/B but trace-relative for VN. "
                             "Only 'A' reproduces the paper figures.")
    parser.add_argument("--rdinv_delta", type=float, default=None,
                        help="Decoupled damping floor for the _rdinv (P,Q diagonal) "
                             "metric. Default None = use --precond_delta (coupled, which "
                             "also floors the small-side C_A/C_B inverse-sqrt). Set it to "
                             "sweep the diagonal floor alone (e.g. VN trace-δ) while "
                             "holding the curvature-inverse floor at --precond_delta.")
    parser.add_argument("--dump_pre_polar_dir", default=None,
                        help="Directory for the pre-polar (H) dump: the whitened-momentum "
                             "matrices msign is applied to (zA/zB at the _polar_ns_guarded "
                             "call sites). Consumed offline by "
                             "lora_playground.lmo_diagnostics to score cheap substitutes "
                             "for msign (REG row/column scaling, RACS two-sided scaling, "
                             "K-step PolarExpress) against the exact spectral-LMO optimum. "
                             "Put this on shared storage (/mnt/ceph/users/<user>/...), not "
                             "in the repo: the tensors are model-sized. Required when "
                             "--dump_pre_polar_every > 0.")
    parser.add_argument("--dump_pre_polar_every", type=int, default=0,
                        help="Step cadence for the pre-polar dump. 0 (default) = OFF. "
                             "Diagnostic only — the update is bit-identical either way.")
    parser.add_argument("--dump_pre_polar_pairs", default=None,
                        help="Comma-separated substrings of LoRA module names to dump "
                             "(e.g. 'layers.0.self_attn.q_proj,layers.15.mlp.down_proj'). "
                             "Default: an evenly-spaced stride of --dump_pre_polar_max_pairs "
                             "pairs, which spans early/late layers and both factor shapes.")
    parser.add_argument("--dump_pre_polar_max_pairs", type=int, default=6,
                        help="How many pairs the default evenly-spaced stride selects. "
                             "Ignored when --dump_pre_polar_pairs is given.")
    parser.add_argument("--cw_metric_init", default="1e-12",
                        help="Init of the CurvatureWhitenLoRA diagonal metric EMAs Q and P. "
                             "DEFAULT '1e-12': a FLOAT ε → P₀=Q₀=εI, the "
                             "branch-free prior-free init (ε ≪ the ~1e-7 curvature scale, so no "
                             "_rdinv step-one branch and no warmup bias; validated to reproduce "
                             "zero-init to ≤5e-4 across all 4 models). Other values are ablations: "
                             "'zero' (legacy; relies on the step-one branch), 'ones' (strong "
                             "identity prior, hurts +0.019), 'delta' (=δ damping floor, also hurts "
                             "since δ≫ curvature). All give an identical step-1 update.")
    parser.add_argument("--cw_nesterov", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Use Nesterov-lookahead momentum (ĝ + β₁·m, Muon "
                             "convention) into the CurvatureWhitenLoRA whiten→polar "
                             "core instead of plain bias-corrected EMA. Default on (Alg 1 "
                             "line 423, the protagonist); --no-cw_nesterov is the ablation. "
                             "The operator-norm rescale makes this a direction-only change.")
    parser.add_argument("--cw_no_radius", action="store_true",
                        help="LEGACY ablation (−adaptive-radius): ρ=lr (flat) instead of "
                             "ρ=lr/(σmax(A)+σmax(B)). The σ_max(W) pin is KEPT — this does NOT "
                             "remove magnitude control; the magnitude-rule ablation is "
                             "--cw_unpinned. Retired from the paper (2026-06-12), kept dormant.")
    parser.add_argument("--cw_rside_switch_frac", type=_float_or_none, default=None,
                        help="CurvatureWhitenLoRA with precond=product: run the product r side for the "
                             "first S = round(F * max_steps) optimizer steps, then precond=one-sided "
                             "(C_B = C_A = I_r) for the rest; d-side P, Q, momentum and the low-rank "
                             "sketch continue untouched. 'none' (default) = off. F=0 is one-sided from "
                             "step 1, F=1 never switches.")
    parser.add_argument("--cw_rside_estimator", type=_str_or_none, default=None,
                        choices=[None, "product", "identity"],
                        help="CurvatureWhitenLoRA: r-side slots in the ESTIMATOR q̂ = (1/r) diag(G_Aᵀ C_B⁻¹ G_A) "
                             "(and the low-rank sketch): product (C⁻¹) or identity (I). Default/none: what "
                             "--precond implies.")
    parser.add_argument("--cw_rside_direction", type=_str_or_none, default=None,
                        choices=[None, "product", "identity"],
                        help="CurvatureWhitenLoRA: r-side slots in the DIRECTION "
                             "C_B^-1/2 msign(C_B^-1/2 M_A Q^-1/2) Q^-1/2: product or identity. Default/none: "
                             "what --precond implies.")
    parser.add_argument("--cw_rside_switch_kind", default="both", choices=["both", "direction", "ramp"],
                        help="What --cw_rside_switch_frac changes after step S: both formulas to identity "
                             "(default), the direction only (estimator stays product), or a ramp C^-p(t), "
                             "p = (1/2) max(0, 1 - (t-S)/R) in both (estimator C^-2p), R = --cw_rside_ramp_steps.")
    parser.add_argument("--cw_rside_ramp_steps", type=int, default=0,
                        help="R for --cw_rside_switch_kind ramp (0 = off).")
    parser.add_argument("--precond", choices=sorted(PRECOND_CHOICES),
                        default=None,
                        help="What fills the two rank-side slots (C_B, C_A) in the "
                             "curvature-whiten family. product: C_B=B^T P B, C_A=A Q A^T "
                             "(PoLoRA). one-sided: C_B=C_A=I EVERYWHERE -- in the p,q "
                             "updates as well as the direction, so "
                             "qhat=(1/r)diag(G_A^T G_A), phat=(1/r)diag(G_B G_B^T) and "
                             "dA=msign(Mhat_A Q^-1/2)Q^-1/2. factorwise: C_B=P_A, C_A=Q_B, "
                             "two persistent r x r EMAs fitted from the factor gradients "
                             "(P_A <- b2 P_A + (1-b2)/d_in G_A Q^-1 G_A^T, mirror for Q_B). "
                             "factorwise-diag: the same fitted EMAs restricted to their "
                             "r diagonal entries, with elementwise inverse roots. "
                             "All four share one (P,Q), one set of p,q updates and the same "
                             "rho=eta/(smax(A)+smax(B)) rule. Default None = inherit the "
                             "optimizer's own setting (product for kl-diag*, factorwise for "
                             "kl-shampoo*).")
    parser.add_argument(
        "--freeze_factorwise_slots", action="store_true",
        help="Resume-only diagnostic for --precond factorwise: load P_A and Q_B "
             "from the checkpoint and keep those two small matrices fixed for "
             "the continuation. P, Q, moments, LoRA factors, and all other "
             "optimizer state continue updating. Requires a successfully loaded "
             "--resume_from checkpoint; false by default.",
    )
    parser.add_argument("--msign", choices=sorted(MSIGN_CHOICES),
                        default="full",
                        help="How accurately the matrix sign is applied to the whitened "
                             "momenta Z_A=C_B^-1/2 Mhat_A Q^-1/2, Z_B=P^-1/2 Mhat_B C_A^-1/2. "
                             "ORTHOGONAL to --precond: that picks the curvature structure, "
                             "this picks how much spectral mixing happens inside the LMO "
                             "direction. full: U=msign(Z). diag: approximate the Gram inside "
                             "the matrix sign by its diagonal, giving "
                             "U_A=Diag(diag(Z_A Z_A^T))^-1/2 Z_A = rownorm(Z_A) and "
                             "U_B=Z_B Diag(diag(Z_B^T Z_B))^-1/2 = colnorm(Z_B) -- no r x r "
                             "matmul or inverse sqrt (RACS-style). With --precond one-sided "
                             "the whole direction is O(rd) rather than O(r^2 d). "
                             "Requires an optimizer that applies a matrix sign at all.")
    parser.add_argument("--cw_no_diag_curv", action="store_true",
                        help="ABLATION (−curvature): force the input/output diagonal "
                             "curvatures to identity → C_A=BᵀB, C_B=AAᵀ (partner-Gram, "
                             "iMuon-like). Tests whether the two-sided diagonal Shampoo "
                             "curvature helps. Requires the diag_metric (protagonist) path.")
    parser.add_argument("--cw_unpinned", action="store_true",
                        help="ABLATION (−pin / the LoRA-Muon step): remove the "
                             "operator-norm magnitude rule — true-scale inverse-sqrt + no "
                             "σ_max(W) rescale, apply dX=−η·W raw. With --cw_no_diag_curv this "
                             "is the bare partner-Gram decoupled sandwich (LoRA-Muon Alg 1). "
                             "UNSTABLE at B=0 — run with --lora_init_b symmetric. Requires "
                             "--precond_method gram_ns.")
    parser.add_argument("--cw_fro_magnitude", action=argparse.BooleanOptionalAction, default=False,
                        help="Frobenius magnitude-rule ablation (CurvatureWhitenLoRA): each factor step is "
                             "rescaled to ||dX||_F = c_X*lr (DiMuon-style per-factor rule), replacing the "
                             "spectral-norm rule rho/sigma_max(W) with rho=lr/(sigma_max(A)+sigma_max(B)). "
                             "Direction unchanged. Incompatible with --cw_unpinned/--cw_no_radius/--cw_solved_rho.")
    parser.add_argument("--cw_merged_fro", action=argparse.BooleanOptionalAction, default=False,
                        help="Merged Frobenius magnitude rule (CurvatureWhitenLoRA; dimuon-split-lora with --dms_split per_factor applies it to DiMuon's directions): rescale each pair's dA, dB by one "
                             "scalar so ||(lora_alpha/r)(B dA + dB A)||_F = lr (dB dA excluded); no radius, no "
                             "sigma_max(W) pin, no rank factor. Incompatible with --cw_unpinned/--cw_no_radius/"
                             "--cw_fro_magnitude/--cw_solved_rho/--cw_step_schedule. Forces the eager optimizer step.")
    parser.add_argument("--head_split_msign", choices=["off", "qk"], default="off",
                        help="CurvatureWhitenLoRA (kl-*-polar-lora, PolarExpress): 'qk' replaces the B-side msign of "
                             "the q_proj / k_proj pairs by a per-attention-head msign over each head's head_dim x r "
                             "row block (layout from the model config); every other pair, the A side, the metric and "
                             "the magnitude rule unchanged. Eager optimizer step only. Default off.")
    parser.add_argument("--lowrank_floor_ref", choices=["diag_max", "lambda_max", "prequential"], default="diag_max",
                        help="kl-lowrank-polar-lora: reference scale of the d-side metric's damping floor. "
                             "'diag_max' (default): D = q/q_max + delta under the rank-k part (floor delta x max "
                             "diag). 'lambda_max': the step applies M0 + delta*lambda_max(M0)*I, M0 = D0^1/2 "
                             "(I + U(K-I)U^T) D0^1/2 with D0 = q/q_max undamped, lambda_max by power iteration "
                             "at each refresh (same closed form, refitted U', K'). 'prequential': M0 + c*I with c "
                             "per pair side chosen from held-out data (two-fold CV before the first refresh, then "
                             "one Newton step per refresh on the prequential Gaussian likelihood of the gradients "
                             "since the last refresh); --precond_delta does not enter. Needs --precond one-sided.")
    parser.add_argument("--damped_placement", choices=["off", "raw", "whitened"], default="off",
                        help="kl-lowrank-polar-lora: damped-inverse d-side metric. 'off' (default): polon's step "
                             "unchanged. 'raw': the d-side metric is (T^ + theta I)^-1 with T^ polon's sketched "
                             "second moment; 'whitened': (T^ + theta' D)^-1, theta' = theta d / tr D (K -> "
                             "(K + theta')/(1 + theta')). theta (polon units: polon's floor is delta) is formed at each "
                             "sketch refresh from the window since the last one and held; 0 before the first refresh.")
    parser.add_argument("--damped_theta_rule", choices=["boundary", "fixed", "spectral"], default="boundary",
                        help="--damped_placement's damping rule (optim.damping_theta). 'boundary' (default): "
                             "theta0 = (r/N_tok) sqrt(nu tr T/(ln d + gamma)) / S, S = rho_p sum_t lr(t), N_tok the "
                             "running mean of loss-bearing tokens per step (docs/notes/nonmyopic_metric.md (15)); "
                             "'fixed': theta = --damped_theta_value; 'spectral': theta = (--damped_G/sqrt d) tr T/max T_jj.")
    parser.add_argument("--damped_theta_value", type=float, default=None,
                        help="--damped_theta_rule fixed: theta in polon units (theta/delta is the floor ratio).")
    parser.add_argument("--damped_G", type=float, default=None,
                        help="--damped_theta_rule spectral: the constant G.")
    parser.add_argument("--damped_log_every", type=int, default=1,
                        help="--damped_placement: log a damped_theta event at every N-th refresh sync (1 = all).")
    parser.add_argument("--lowrank_floor_pq_every", type=int, default=1,
                        help="kl-lowrank-polar-lora, --lowrank_floor_ref prequential only: add the step's gradient "
                             "to the selector's window (moments, or the first window's CV folds) only on steps "
                             "t with t %% N == 0 (default 1 = every step).")
    parser.add_argument("--lowrank_refresh_core", choices=["eigh", "ns"], default="eigh",
                        help="kl-lowrank-polar-lora: how a Nystrom refresh turns the l x l Rayleigh-Ritz matrix into "
                             "the step's rank-k part. eigh (default): its top-k eigenpairs by KL mass (U, diagonal K). "
                             "ns: no eigendecomposition -- warm-started subspace iteration on "
                             "(K^1/2 - K^-1/2)^2 for the k-subspace, a k x k core Kc and Kc^-1/2 by Gram Newton-Schulz; "
                             "the step applies I + U(Kc^-1/2 - I)U^T. Needs --lowrank_floor_ref diag_max, "
                             "--no-lowrank_live_spectrum, --lowrank_innovation off, --lowrank_dside_power 1.")
    parser.add_argument("--lowrank_dside_power", type=float, choices=[1.0, 0.5], default=1.0,
                        help="kl-lowrank-polar-lora: net d-side power of the direction. 1 (default): "
                             "msign(M S) S^T with S S^T = D^-1/2 R^-1 D^-1/2 (the full metric inverse). 0.5: DiMuon's "
                             "split, S = D^-1/4 (I + U(K^-1/4 - I)U^T), S S^T = D^-1/4 R^-1/2 D^-1/4 (each metric "
                             "factor at power 1/2; D keeps its delta floor under the power). Needs "
                             "--lowrank_floor_ref diag_max, --head_block_base off, --lowrank_innovation off.")
    parser.add_argument("--cw_rside_whiten", choices=["msign", "expected_gram"], default="msign",
                        help="kl-lowrank-polar-lora with --precond one-sided: r-side whitening of the direction. "
                             "'msign' (default) = msign(M S), the instantaneous Gram of the whitened momentum; "
                             "'expected_gram' = L^-1/2 M S, L the EMA (curvature_beta) of the whitened gradients' "
                             "r x r Gram plus a two-fold held-out ridge (LowRankCurvatureWhitenLoRA._rsw_*). "
                             "Eager optimizer step only.")
    parser.add_argument("--msign_precision", choices=["fp32", "fp16", "bf16", "fp16k"], default="fp32",
                        help="GEMM operand precision of the Gram-space PolarExpress msign (optim.msign_gram_shared; "
                             "fp32 accumulation either way): the curvature-whiten family's paired msign (kl-lowrank-"
                             "polar-lora with --polar_method polar_express) and dimuon-lora with --dimuon_msign gram. "
                             "fp32 (default) = unchanged. Iterations: --muon_ns_steps. Intended shared production "
                             "setting for both optimizers: fp16 at 6 iterations (scripts/bench/msign_shared_routine.py). "
                             "fp16k = fp16 storage between products with fused Triton kernels "
                             "(lora_playground/kernels/gram_polar.py; eager torch fallback without a working tl.dot).")
    parser.add_argument("--dimuon_msign", choices=["vendored", "gram"], default="vendored",
                        help="dimuon-lora's matrix sign. vendored (default, unchanged) = third_party.dimuon."
                             "_polar_express (fp16, 5 steps); gram = the recipe's routine (optim.msign_gram_shared) "
                             "at --muon_ns_steps iterations and --msign_precision (dimuon_gram.DimuonGramMsign).")
    parser.add_argument("--cw_lowp_gemms", default="",
                        help="kl-lowrank-polar-lora: comma list of step parts whose GEMMs take bf16 inputs with fp32 "
                             "accumulation (default '' = none, every product fp32/TF32): 'apply' (the low-rank "
                             "R^-1/2 applies before and after msign), 'sketch' (the sketch increment "
                             "Zw^T [Zw U | Zw G]), 'mfro' (the r x r Grams of the merged-Frobenius magnitude rule); "
                             "'apply_fp16' / 'sketch_fp16' / 'mfro_fp16': the same parts with max-scaled fp16 inputs; "
                             "'sketch_fp16c': the sketch in fp16 with a constant prescale; 'fold_fp16' (needs "
                             "--cw_fold_apply): the fold's two d-sized products in fp16, last step's per-pair "
                             "max|a| as a power-of-two scale; 'mfro_fp16c': the merged rule's dA dA^T, dB^T dB in fp16 with a "
                             "constant prescale.")
    parser.add_argument("--cw_fold_apply", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora: one R^-1 apply instead of the R^-1/2 applies before and after "
                             "msign (Gram-form msign, exact algebra; needs msign_precision fp32).")
    parser.add_argument("--cw_momentum_dtype", choices=["fp32", "bf16"], default="fp32",
                        help="kl-lowrank-polar-lora: storage dtype of the momentum (bf16 as DiMuon: formed in fp32, "
                             "used unrounded, stored rounded).")
    parser.add_argument("--cw_stacked_state", action=argparse.BooleanOptionalAction, default=False,
                        help="kl-lowrank-polar-lora: LoRA factors, their grads and the momentum stored as views into "
                             "one stacked buffer per shape group, so the step gathers and scatters nothing "
                             "(single process, fp32 factors).")
    parser.add_argument("--cw_step_fuse", default="",
                        help="kl-lowrank-polar-lora: comma list of memory-pass removals in the step (default '' = "
                             "none): 'u16' (a persistent fp16 copy of the compact int8 U, refreshed where U changes, "
                             "instead of a per-step dequantization; 2 bytes per U entry of device memory), 'mfro' "
                             "(the unwhiten, the merged rule's ||W||_F and its fp16 Gram operand, and the update "
                             "formed without materializing W or the unit direction), 'sketch_g' (sketch_fused reads "
                             "the stacked grads, clip scale on W: no s*g copies), 'sketch_wide' (one-pass-over-g "
                             "projection kernel), 'sketch_sq' (that kernel also forms the one-sided Q/P column sums "
                             "of squares). Same algebra, fp32 rounding.")
    parser.add_argument("--cw_mfro_gram_resync", type=int, default=0,
                        help="kl-lowrank-polar-lora with --cw_merged_fro: keep B^T B and A A^T as running state "
                             "updated from the step's own Grams, re-formed exactly every N steps (0 = off).")
    parser.add_argument("--cw_mfro_s_every", type=int, default=1,
                        help="kl-lowrank-polar-lora with --cw_merged_fro: compute the merged rule's Grams and step "
                             "size s every m steps; in between reuse s / lr with a fresh ||W|| (1 = every step).")
    parser.add_argument("--head_block_base", choices=["off", "on"], default="off",
                        help="kl-lowrank-polar-lora with --precond one-sided: 'on' replaces the diagonal base D of the "
                             "d-side metric D^1/2 (I + U(K-I)U^T) D^1/2 by a head-block-diagonal base (EMA of the "
                             "head_dim x head_dim blocks of the same statistic) on the q/k/v_proj output (B) and "
                             "o_proj input (A) sides, the Nystrom rank-k part estimated in its whitened coordinates "
                             "(head layout from the model config). Every other side unchanged. Eager optimizer step "
                             "only. Default off.")
    parser.add_argument("--cw_merged_keep_split", action=argparse.BooleanOptionalAction, default=False,
                        help="With --cw_merged_fro: apply the merged rule's one per-pair scalar to the STANDARD rule's "
                             "dA, dB (spectral normalization and c_A, c_B kept), so ||(lora_alpha/r)(B dA + dB A)||_F = lr "
                             "while the dA : dB magnitude ratio is the standard rule's. Requires --cw_merged_fro.")
    parser.add_argument("--cw_solved_rho", action="store_true",
                        help="SOLVED magnitude rule (GPT-opt polora_attn solved_rho port): "
                             "size ρ by the positive root of ρ·t+ρ²=η with t=‖B·U_A+U_B·A‖₂ "
                             "measured, instead of the bound ρ=η/(σmax(A)+σmax(B)). Keeps the "
                             "certificate ‖Δ(BA)‖₂≤η while spending the full budget. "
                             "Incompatible with --cw_unpinned/--cw_no_radius.")
    parser.add_argument("--cw_step_schedule", default=None,
                        help="JSON {stat: median|rss, steps, S}: rescale each step by one global "
                             "multiplier so the median (or root-sum-square) over layers of "
                             "||B dA + dB A||_F equals S(step). Replays a reference run's realized "
                             "merged-step schedule. kl-diag-polar-lora only.")
    parser.add_argument("--cw_rebalance_every", type=int, default=0,
                        help="Every K optimizer steps, re-factor each LoRA pair into the "
                             "balanced gauge B'ᵀB' = A'A'ᵀ with B'A' = BA unchanged, "
                             "transporting m_A, m_B (utils.balance_lora_pair). 0 = off. "
                             "kl-diag-polar-lora with --precond_method gram_ns only.")
    parser.add_argument("--cw_factor_a", type=float, default=0.0,
                        help="Per-factor shape exponent for A: c_A=(r/d_in)^a, folded "
                             "into the operator-norm radius (product cap preserved). "
                             "0=current (equal radius). Rules: Keller a=0, MuP a=0.5, "
                             "Codex-rowspace a=0.25.")
    parser.add_argument("--dms_split", default="per_factor", choices=["per_factor", "balanced", "fixed_w", "curv_w", "balance_w"],
                        help="dimuon-split-lora: A/B split of the merged step. per_factor = DiMuon's own dA/dB scaling; "
                             "balanced = ||B dA||_F = ||dB A||_F per pair; fixed_w = B-branch energy share --dms_w; "
                             "curv_w = per-pair w_i = c_A/(c_A+c_B) from Kronecker-diagonal (KL-diag) curvature; "
                             "balance_w = w_i = clip(1/2 + --dms_balance_gain * delta_i, 0.02, 0.98) with "
                             "delta_i = (|A|^2-|B|^2)/(|A|^2+|B|^2), steering the factors toward |A|_F = |B|_F. "
                             "Pair energy kept; global size from --cw_step_schedule.")
    parser.add_argument("--dms_w", type=float, default=0.5,
                        help="dimuon-split-lora: B-branch energy share ||dB A||^2/(||B dA||^2+||dB A||^2) for --dms_split fixed_w.")
    parser.add_argument("--dms_balance_gain", type=float, default=1.0,
                        help="dimuon-split-lora --dms_split balance_w: gain on the factor imbalance delta (DiMuon's own split is ~0.5).")
    parser.add_argument("--cw_factor_b", type=float, default=0.0,
                        help="Per-factor shape exponent for B: c_B=(d_out/r)^b. "
                             "0=current. Keller/MuP/Codex all use b=0.5 (expansion side).")
    parser.add_argument("--polar_core_remix_alpha", type=float, default=0.0,
                        help="Experimental core-coordinate remix coefficient. "
                             "0 disables it. Nonzero values replace the row(A) / "
                             "col(B) projections of (u_A, u_B) with remixed "
                             "versions before the Picard / polar pipeline.")
    parser.add_argument("--anderson_m", type=int, default=0,
                        help="Anderson(m) acceleration depth for the Picard inner "
                             "loop in adam-polar-product-lora-coupled. m=0 disables "
                             "(plain Picard, default). m>=1 keeps the last m (input, "
                             "output) iterates and mixes via Type-II Anderson; "
                             "expect 3-5 effective iters to converge in regimes "
                             "where plain Picard needs 16.")
    parser.add_argument("--anderson_reg", type=float, default=1e-10,
                        help="Tikhonov regularizer on the Anderson LSQ Gram matrix.")
    parser.add_argument("--soap_beta", type=float, default=0.95,
                        help="EMA factor for the r×r covariance matrices L_A=EMA(gA gA^T), "
                             "R_B=EMA(gB^T gB) used by adam-soap-polar-product-lora. "
                             "0.95 is the SOAP-paper default.")
    parser.add_argument("--soap_refresh_every", type=int, default=1,
                        help="Cadence (in steps) for re-eigendecomposing L_A, R_B to refresh "
                             "the SOAP eigenbases Q_A, Q_B in adam-soap-polar-product-lora. "
                             "Q stays at identity until the first refresh, so the first "
                             "soap_refresh_every-1 steps reduce exactly to "
                             "adam-polar-product-lora.")
    parser.add_argument("--beta1", type=float, default=0.9,
                        help="Adam β₁ (momentum). Default 0.9.")
    parser.add_argument("--beta2", type=float, default=0.999,
                        help="Adam β₂ (variance EMA). Default 0.999. β₂=0 disables EMA "
                             "(instant per-step variance — tests whether EMA of v matters "
                             "for polar-pipeline upstream).")
    parser.add_argument("--polar_method", type=str, default="ns",
                        choices=["ns", "ns_hybrid", "polar_express", "ssc"],
                        help="Polar approximation method in adam-polar-product-lora's _polar_pipeline; "
                             "the curvature-whiten family accepts 'ns' and 'polar_express' for its msign. "
                             "'ns' = standard degree-3 Newton-Schulz (default). "
                             "'ns_hybrid' = DeepSeek-V4 §2.4 two-stage degree-5 (8 aggressive + 2 refine). "
                             "'polar_express' = Amsel et al. arXiv:2505.16932 per-iteration optimal degree-5. "
                             "'ssc' = SPECTRA (arXiv:2603.14315) soft spectral clipping h_c(σ)=σ/√(1+(σ/c)²). "
                             "Requires --ssc_c.")
    parser.add_argument("--ssc_c", type=float, default=None,
                        help="SSC clipping threshold c (σ-units). Mutually exclusive with --ssc_kappa; "
                             "exactly one is required when --polar_method ssc. "
                             "Input to _ssc_misr_batched is post-§2.5-rescale (σ_max≈1), so c is in "
                             "fraction-of-σ_max units.")
    parser.add_argument("--ssc_kappa", type=float, default=None,
                        help="SSC κ-adaptive target rank-normalized energy "
                             "(1/r) Σ_i (h_c(s_i)/h_c(1))². Mutually exclusive with --ssc_c. "
                             "c is solved per-pair per-step via bisection. "
                             "Achievable range: (‖s‖²/r, 1] on the §2.5-rescaled spectrum; "
                             "concentrated LoRA polar inputs imply useful κ ≳ 0.1.")
    parser.add_argument("--ssc_nsteps", type=int, default=10,
                        help="MISR (matrix iterative soft-clipping) iteration count for SSC. "
                             "Default 10 matches the production-validated SSC κ-adaptive runs; "
                             "increase only as an explicit behavior change.")
    parser.add_argument("--ssc_kappa_refresh_every", type=int, default=1,
                        help="κ-adaptive SSC: refresh per-pair cached c every N steps "
                             "(amortizes the eigvalsh+bisection across N steps). N=1 reproduces "
                             "per-step solving (default). Independent caches per Picard inner iter. "
                             "Only consulted when --polar_method ssc and --ssc_kappa are set.")
    parser.add_argument("--ssc_kappa_solver", type=str, default="eigvalsh",
                        choices=["eigvalsh", "misr_bisect", "stable_rank"],
                        help="κ-adaptive c solver. 'eigvalsh' = exact bisection on full "
                             "r×r spectrum (production default; launch-bound on small r). "
                             "'misr_bisect' = warm-started K-candidate bisection on MISR "
                             "F-norm (no eigvalsh). Best when launch-bound at small r. "
                             "'stable_rank' = stateless one-spike-plus-flat-tail c from "
                             "normalized stable rank; no eigvalsh, bisection, or c cache.")
    parser.add_argument("--ssc_kappa_bisect_iters", type=int, default=3,
                        help="K for --ssc_kappa_solver misr_bisect. Warm-started bisection in "
                             "log-c using K MISR runs. K=3 gives ~6%% accuracy with window=0.5.")
    parser.add_argument("--ssc_kappa_bisect_mode", type=str, default="sequential",
                        choices=["sequential", "parallel"],
                        help="Bisection strategy for --ssc_kappa_solver misr_bisect. "
                             "'sequential' = K MISR launches, classical bisection (default). "
                             "'parallel' = K log-spaced candidates per pair in one batched "
                             "MISR launch on (K*N, r, d); argmin |κ-target| picks the winner. "
                             "Parallel is coarser per K (residual log_window/(K-1) vs "
                             "log_window/2^K) but launches once — wins when launch-bound at "
                             "small r. To match seq-K=3 accuracy use par-K=9.")
    parser.add_argument("--ssc_kappa_bisect_nsteps_eval", type=int, default=None,
                        help="MISR nsteps for the parallel MISR-bisect κ-evaluator pass. "
                             "Default None means 2 × --ssc_nsteps. The winner apply pass "
                             "stays at --ssc_nsteps, preserving the production SSC apply "
                             "behavior while making candidate scoring less sensitive to "
                             "MISR under-convergence.")
    parser.add_argument("--ssc_kappa_cache_share_picard",
                        type=lambda s: str(s).lower() not in {"0", "false", "no"},
                        default=False,
                        help="κ-adaptive SSC: share the per-pair cached c across Picard inner "
                             "iterations (n=0 solves; n=1 reuses). The original snapshot test "
                             "measured DOWNSTREAM dA error (p50<1.1%%, p99<3.3%%) and concluded "
                             "share=True was safe. The in-training eigvalsh-comparison diagnostic "
                             "(--ssc_kappa_diagnose_eigvalsh) later showed share=True produces "
                             "factor 3-5x c-error on side A at n=1: side A's X spectrum changes "
                             "significantly between Picard iters due to the B^T @ dB @ A cross-"
                             "coupling correction, so reusing n=0's c at n=1 is meaningfully wrong. "
                             "Default flipped to False (correctness > 1.3%% wall savings); set "
                             "True only to reproduce legacy runs. Only consulted when "
                             "--polar_method ssc, --ssc_kappa set, and --picard_iters > 1.")
    parser.add_argument("--ssc_kappa_cache_ema_beta", type=float, default=None,
                        help="κ-adaptive SSC: when set, cache a log-space EMA of freshly "
                             "solved c values for warm-starts and non-refresh reuse steps. "
                             "Refresh steps still apply the freshly solved c; the EMA only "
                             "changes the cached value used between refreshes and as the "
                             "next kpar warm start. Default None preserves last-value cache "
                             "behavior.")
    parser.add_argument("--ssc_kappa_cross_group_eigvalsh",
                        type=lambda s: str(s).lower() not in {"0", "false", "no"},
                        default=True,
                        help="κ-adaptive SSC: batch eigvalsh across shape groups. "
                             "Stacks per-group (Ng, r, r) Grams into one (N_total, r, r) "
                             "eigvalsh + bisect per (side, picard iter) — at OLMo-2-1B "
                             "all-linear (3 shape groups, picard=2), collapses 12 small "
                             "eigvalsh launches into 4. Pure speedup at uniform r across "
                             "groups; silently disabled if r differs or fw_linearization=full. "
                             "Default True. Only consulted when --magnitude_rule "
                             "spectral_chord_tight_clean, --polar_method ssc, --ssc_kappa set, "
                             "and --ssc_kappa_solver eigvalsh.")
    parser.add_argument("--ssc_kappa_diagnose_eigvalsh",
                        type=lambda s: str(s).lower() not in {"0", "false", "no"},
                        default=False,
                        help="DIAGNOSTIC: at every polar call, also solve c via "
                             "eigvalsh on the same X and log per-pair |log(c_used) - "
                             "log(c_eigvalsh)|. Doubles eigvalsh work — only enable "
                             "for accuracy validation runs (e.g. kpar K=3 R=5). Per-step "
                             "events emit as JSONL `ssc_c_diag` with p50/p99/max log-error.")
    parser.add_argument("--ssc_kappa_diagnose_start_step", type=int, default=1,
                        help="When --ssc_kappa_diagnose_eigvalsh is enabled, "
                             "start emitting eigvalsh c-reference diagnostics "
                             "at this optimizer step. Default 1 preserves "
                             "existing behavior.")
    parser.add_argument("--ssc_kappa_diag_ema_beta", type=float, default=None,
                        help="DIAGNOSTIC: when --ssc_kappa_diagnose_eigvalsh is enabled, "
                             "also maintain a per-cache log-space EMA of eigvalsh true c "
                             "and log errors against that smoothed reference. Default None "
                             "logs only instantaneous true-c errors.")
    parser.add_argument("--ssc_kappa_warmup_steps", type=int, default=5,
                        help="κ-adaptive SSC: refresh every step for the first M steps before "
                             "honoring --ssc_kappa_refresh_every. At LoRA init the polar input's "
                             "spectrum is rank-deficient ⇒ κ-target unreachable ⇒ bisection "
                             "saturates at c_lo and a degenerate c gets cached. Default 5 covers "
                             "the early-step spread-out window. Only consulted when --ssc_kappa "
                             "and --ssc_kappa_refresh_every > 1.")
    parser.add_argument("--polar_sigma_power", type=float, default=None,
                        help="HTMuon (arXiv:2603.10067) σ → σ^p generalized polar. "
                             "None = use Newton-Schulz (default Muon polar). "
                             "0 = exact polar via SVD. p ∈ (0,1) = heavier-tailed update. "
                             "1 = no orthogonalization. HTMuon paper default p=0.125.")
    parser.add_argument("--polar_norm_dir", type=str, default="frob",
                        choices=["frob", "row", "col", "row_col", "col_row"],
                        help="Muon+ (arXiv:2602.21545) post-orthogonalization normalization "
                             "direction applied in adam-polar-product-lora's _polar_pipeline. "
                             "'frob' = original Frobenius RMS-align (default, no change). "
                             "'row'/'col' = unit-ℓ₂ per row/col of the orthogonalized output, "
                             "then rescale to ‖u‖_F. 'row_col'/'col_row' = composed.")
    parser.add_argument("--wandb_project", default=None, help="W&B project name. Omit to disable W&B.")
    parser.add_argument("--wandb_run_name", default=None, help="W&B run name. Auto-generated from key params if omitted.")
    parser.add_argument(
        "--checkpoint_dir", default=None,
        help="Directory for step-continuous checkpoints (one `ckpt_step{N}` "
             "subdir per save). If unset, no checkpoints written. Use with "
             "--resume_from to recover from SLURM wall-timeouts. Normal "
             "resume reseeds via (seed, step); pass --resume_debug_replay "
             "for opt-in bitwise-debug replay.",
    )
    parser.add_argument(
        "--checkpoint_every", type=int, default=None,
        help="Save cadence in steps. Default = --eval_every (one save per "
             "eval). Set higher (e.g. 1000) to save less often than eval — "
             "useful for long runs where save I/O is non-trivial. The final "
             "step always saves regardless of this cadence.",
    )
    parser.add_argument(
        "--checkpoint_extra_steps", default="",
        help="Comma-separated extra step indices at which to also save a full checkpoint "
             "(adapter + optimizer state), beside the --checkpoint_every cadence. For "
             "diagnostics that need optimizer state at irregular steps (e.g. bracketing a "
             "low-rank refresh). Combine with --checkpoint_keep_last 0 to keep them all.",
    )
    parser.add_argument(
        "--checkpoint_keep_fracs", default="",
        help="Comma-separated fractions f of --max_steps (e.g. 0.1,0.25,0.5,0.75,1.0): save a full "
             "checkpoint at step round(f*max_steps) and keep it past --checkpoint_keep_last pruning and "
             "the clean-finish cleanup (which then deletes only the other checkpoints). Default off.",
    )
    parser.add_argument(
        "--persist_probe_modules", default="",
        help="Comma-separated LoRA module paths (e.g. layers.3.self_attn.q_proj). Opt-in persistence "
             "probe: accumulate fp32 step Grams sum dA^T dA (d_in x d_in) and sum dB dB^T (d_out x d_out) "
             "and the step count between consecutive --checkpoint_keep_fracs checkpoints; written as "
             "persist_probe.pt in each checkpoint dir, reset at each kept step. Requires "
             "--checkpoint_keep_fracs. Default off (no code path runs).",
    )
    parser.add_argument(
        "--optim_step_timing", action="store_true",
        help="Timing bench: synchronize around optimizer.step() (and the Nystrom refresh, when the "
             "optimizer has one) every step and log an `optim_step_time` event with step_sec, optim_sec, "
             "refresh_sec (lora_playground/optim_step_timing.py). Off = no code path runs.",
    )
    parser.add_argument(
        "--optim_step_profile_steps", default="",
        help="With --optim_step_timing: comma-separated steps whose optimizer.step() runs under "
             "torch.profiler; the top ops by CUDA time are appended to --optim_step_profile_out.",
    )
    parser.add_argument("--optim_step_profile_out", default=None)
    parser.add_argument(
        "--halt_after_step", type=int, default=None,
        help="Stop the loop after this step (after its checkpoint save) WITHOUT changing "
             "--max_steps, so the lr schedule is the full run's. Checkpoints are retained "
             "(the run is not a clean finish).",
    )
    parser.add_argument(
        "--resume_branch", action="store_true",
        help="Branch from --resume_from (a checkpoint of ANOTHER run): allow the checkpoint-lineage fork "
             "even when this run's optimizer flags differ from the parent's (resume never re-reads "
             "optimizer flags; they come from this command line), refuse to start without a loadable "
             "checkpoint, and log a resume_branch event naming the parent checkpoint.",
    )
    parser.add_argument(
        "--eval_extra_steps", default="",
        help="Comma-separated extra steps at which to also run the held-out eval (beside --eval_every).",
    )
    parser.add_argument(
        "--branch_decay_steps", type=int, default=None,
        help="With --resume_from: replace the rest of the parent's lr schedule by a linear decay "
             "from the lr in effect at the checkpoint step to 0 over this many steps L, keeping the "
             "optimizer state. --max_steps must be checkpoint_step + L. Logs a branch_decay event "
             "(parent ckpt, L, start lr). Refuses to start without a loadable checkpoint.",
    )
    parser.add_argument(
        "--resume_replay_fast", action="store_true",
        help="With --resume_replay_original_dataloader: skip the parent's microbatches at the index level "
             "(skip_batches_loader: same shuffle, no data fetched) instead of iterating the loader.",
    )
    parser.add_argument(
        "--resume_parent_grad_accum_steps", type=int, default=None,
        help="grad_accum_steps of the run that wrote the --resume_from checkpoint, when it differs from "
             "this run's (e.g. a batch-128 branch from a batch-16 trunk). Sets the "
             "--resume_replay_original_dataloader skip to ckpt_step x this, so the stream continues at the "
             "parent's position, and the single-pass slot count. Default: --grad_accum_steps.",
    )
    parser.add_argument(
        "--checkpoint_keep_last", type=int, default=2,
        help="Keep this many most-recent checkpoints; delete older. Default 2 "
             "= one as a stable fallback, one in-flight. Set 0 to keep all.",
    )
    parser.add_argument(
        "--keep_checkpoints", action="store_true",
        help="By default, the checkpoint dir is deleted after the run reaches "
             "--max_steps (or --target_eval_loss). Pass this flag to retain "
             "checkpoints for later inspection or warm-start use. Failed/"
             "aborted runs (NaN abort, etc.) always retain checkpoints "
             "regardless of this flag.",
    )
    parser.add_argument(
        "--resume_override_lr", action="store_true",
        help="With --resume_from: after loading the checkpoint, set every param group's lr and the "
             "scheduler's base_lrs to --lr instead of the checkpoint's lr, and allow the lineage "
             "fork. For step-size swap experiments (train at lr1, continue at lr2).",
    )
    parser.add_argument(
        "--resume_from", default=None,
        help="Path to a specific checkpoint dir, OR a parent dir containing "
             "`ckpt_step{N}` children (auto-picks the latest). Idempotent: if "
             "the path doesn't exist or has no checkpoints, runs from step 1. "
             "Lets the same launch command work on first submission and on "
             "resubmission after wall-timeout.",
    )
    parser.add_argument(
        "--resume_replay_original_dataloader", action="store_true",
        help="DEBUG: when resuming, preserve the original single-pass dataloader "
             "order by keeping the base seed/sampler epoch and skipping "
             "resumed_step * grad_accum_steps microbatches before training. "
             "This is intended for deterministic failure localization, not "
             "normal wall-timeout resume.",
    )
    parser.add_argument(
        "--resume_debug_replay", action="store_true",
        help="DEBUG: bitwise-oriented resume path. Restores checkpointed "
             "Python/NumPy/torch RNG state after rebuilding and aligning the "
             "original dataloader stream. Implies "
             "--resume_replay_original_dataloader. Old checkpoints without "
             "RNG state still load but cannot fully restore RNG.",
    )
    parser.add_argument(
        "--snapshot_steps", default="",
        help="Comma-separated step indices at which to write a diagnostic "
             "snapshot (pre-step A, B and pre-σmax u_A, u_B per pair, plus "
             "the standard pair_state/group_state). Snapshots are written to "
             "<snapshot_dir>/step_{N} and are never pruned. Empty = disabled.",
    )
    parser.add_argument(
        "--snapshot_dir", default=None,
        help="Directory for diagnostic snapshots. Required when "
             "--snapshot_steps is non-empty.",
    )
    from lora_playground import schedule_free as _sf
    _sf.add_args(parser)
    return parser


def resolve_device(args, world_size, local_rank):
    """Torch device, bf16 flag and model dtype for this process; enables TF32 on CUDA unless --no_tf32."""
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    # Under DDP, pin to the LOCAL_RANK device. init_distributed() already
    # called torch.cuda.set_device(local_rank); make `device` consistent.
    if device.type == "cuda" and world_size > 1:
        device = torch.device(f"cuda:{local_rank}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false.")
    if device.type == "cuda" and not args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    use_bf16 = args.bf16 and device.type == "cuda"
    dtype = torch.bfloat16 if use_bf16 else None
    return device, use_bf16, dtype


def load_datasets(args):
    """Tokenizer and (train, eval) datasets; packs the train side for a legacy packed_v1 cache.

    Returns (tokenizer, train_dataset, eval_dataset, docs_per_slot_mean)."""
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.data_dir:
        train_dataset = load_from_disk(os.path.join(args.data_dir, "train"))
        eval_dataset = load_from_disk(os.path.join(args.data_dir, "eval"))
    else:
        train_raw, eval_raw = load_splits(args)
        if args.data_pipeline_version.startswith("packed_v1"):
            train_dataset, eval_dataset = tokenize_splits_with_boundary(
                train_raw, eval_raw, tokenizer, args,
            )
        else:
            train_dataset, eval_dataset = tokenize_splits(
                train_raw, eval_raw, tokenizer, args,
            )

    # Under packed_v1+, the train dataset is packed-slot rows: each row
    # has `input_ids`, `labels`, `position_ids`, `doc_lens` all at length
    # seq_length (except doc_lens which is variable). Two routes:
    #
    #   (a) packed_v1.1+ (preferred): the on-disk cache is ALREADY packed
    #       at prepare_data time. train.py skips re-packing.
    #   (b) packed_v1 legacy: cache holds per-doc rows; pack at startup.
    #       Wastes CPU per run + non-deterministic slot ordering across
    #       seeds. Kept for backward compat loading of pre-2026-05-14
    #       caches.
    #
    # Detection: a pre-packed cache has the `labels` column; an unpacked
    # cache has only `input_ids` + `prompt_len`.
    docs_per_slot_mean = None
    is_packed_pipeline = args.data_pipeline_version.startswith("packed_v1")
    if is_packed_pipeline:
        cache_is_prepacked = (
            "labels" in train_dataset.column_names
            and "position_ids" in train_dataset.column_names
        )
        if cache_is_prepacked:
            n_slots = len(train_dataset)
            if is_main():
                print(
                    f"# {args.data_pipeline_version}: cache pre-packed at "
                    f"prepare_data time ({n_slots} slots @ seq={args.max_seq_length})",
                    flush=True,
                )
        else:
            n_docs_pre = len(train_dataset)
            train_dataset = pack_train_dataset(
                train_dataset,
                seq_length=args.max_seq_length,
                pad_token_id=tokenizer.pad_token_id,
            )
            n_slots = len(train_dataset)
            docs_per_slot_mean = (n_docs_pre / max(n_slots, 1)) if n_slots else None
            if is_main():
                print(
                    f"# {args.data_pipeline_version}: {n_docs_pre} docs → "
                    f"{n_slots} slots at train-time pack (mean "
                    f"{docs_per_slot_mean:.2f} docs/slot @ seq={args.max_seq_length}). "
                    f"Prefer a packed cache (packed_v1.1+) to avoid this re-pack.",
                    flush=True,
                )
    return tokenizer, train_dataset, eval_dataset, docs_per_slot_mean


def resume_parent_grad_accum(args) -> int:
    """Microbatches per step of the run that wrote the resumed checkpoint (--resume_parent_grad_accum_steps,
    default this run's --grad_accum_steps): the replayed-dataloader skip is parent_step x this."""
    v = getattr(args, "resume_parent_grad_accum_steps", None)
    return int(v) if v else int(args.grad_accum_steps)


def check_single_pass(args, train_dataset, world_size, docs_per_slot_mean):
    """Raise unless max_steps x batch x accum x world_size fits one epoch (or --allow_multi_epoch)."""
    # Single-pass invariant: all training in this project must be one epoch
    # or less. Multi-epoch sweeps mix capacity-to-fit-the-subset effects with
    # per-step optimization quality, which makes optimizer comparisons
    # uninterpretable. (See: 8k-step runs invalidated 2026-05-04 because they
    # ran ~3.5 epochs over the 32k-sample subset.) Refuse to start if the
    # global step counter would consume more dataset units than exist.
    # Override with --allow_multi_epoch only for explicit experiments.
    #
    # Under packed_v1, len(train_dataset) is the number of PACKED SLOTS, not
    # docs. Each doc lives in exactly one slot, so single-pass-at-slot-level
    # is single-pass-at-doc-level — the math is the same, only the unit
    # changes. The error wording adapts so the reported number matches the
    # underlying counter.
    units_consumed = (
        args.max_steps * args.batch_size * args.grad_accum_steps * world_size
    )
    if getattr(args, "branch_decay_steps", None):
        # A branch replays its parent's stream to the checkpoint step (max_steps - L) at the
        # parent's accumulation, then takes L steps at its own.
        parent_steps = args.max_steps - args.branch_decay_steps
        units_consumed = (parent_steps * resume_parent_grad_accum(args)
                          + args.branch_decay_steps * args.grad_accum_steps) * args.batch_size * world_size
    unit_name = "slot" if args.data_pipeline_version.startswith("packed_v1") else "sample"
    if units_consumed > len(train_dataset) and not getattr(args, "allow_multi_epoch", False):
        n_units = len(train_dataset)
        msg = (
            f"Multi-epoch training blocked: max_steps × batch_size × grad_accum × world_size "
            f"= {args.max_steps} × {args.batch_size} × {args.grad_accum_steps} × {world_size} = "
            f"{units_consumed:,} {unit_name}s, but train dataset has only "
            f"{n_units:,} {unit_name}s "
            f"(~{units_consumed / max(n_units, 1):.2f} epochs). "
        )
        if args.data_pipeline_version.startswith("packed_v1") and docs_per_slot_mean is not None:
            msg += (
                f"Note: under packed_v1, {n_units:,} slots ≈ "
                f"{int(n_units * docs_per_slot_mean):,} docs (mean "
                f"{docs_per_slot_mean:.2f} docs/slot). "
            )
        msg += (
            "Either reduce --max_steps, increase --max_train_samples / dataset "
            "size, or pass --allow_multi_epoch if multi-epoch is the intent."
        )
        raise ValueError(msg)


def build_loaders(args, train_dataset, eval_dataset, tokenizer, *, device, use_bf16, world_size, rank):
    """Train/eval collators, samplers and DataLoaders. Returns (train_loader, eval_loader, train_sampler)."""
    # Collators: packed_v1 uses PackingCollator (train, pre-packed slots)
    # + PadToMaxCollator (eval, per-doc pad-to-max for static shape under
    # compile). unpacked_v0 keeps the legacy dynamic-shape path.
    if args.data_pipeline_version.startswith("packed_v1"):
        # Mask dtype tracks the model dtype so additive 4D mask casts
        # cleanly inside SDPA. bf16 model → bf16 mask; fp32 model → fp32.
        mask_dtype = torch.bfloat16 if use_bf16 else torch.float32
        train_collator = PackingCollator(
            seq_length=args.max_seq_length,
            mask_dtype=mask_dtype,
        )
        eval_collator = PadToMaxCollator(
            seq_length=args.max_seq_length,
            pad_token_id=tokenizer.pad_token_id,
        )
    else:
        legacy_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=False,
        )
        train_collator = legacy_collator
        eval_collator = legacy_collator
    # Under DDP each rank reads a disjoint shard of the dataset via
    # DistributedSampler. Single-process keeps the original simple shuffle.
    # Workers per process are scaled down so we don't oversubscribe CPUs.
    per_proc_workers = max(1, args.num_workers // max(world_size, 1))
    if world_size > 1:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank,
            shuffle=True, seed=args.seed, drop_last=True,
        )
        eval_sampler = DistributedSampler(
            eval_dataset, num_replicas=world_size, rank=rank,
            shuffle=False, drop_last=False,
        )
    else:
        train_sampler = None
        eval_sampler = None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=True,
        collate_fn=train_collator,
        num_workers=per_proc_workers,
        pin_memory=device.type == "cuda",
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=eval_sampler,
        collate_fn=eval_collator,
        num_workers=per_proc_workers,
        pin_memory=device.type == "cuda",
    )
    return train_loader, eval_loader, train_sampler


def build_model(args, *, device, dtype, world_size, local_rank):
    """PEFT model (+ kernel compile, + non-zero B init). Returns (peft, parsed_target_modules, svd_rank)."""
    parsed_target_modules = parse_target_modules(args.target_modules)
    svd_rank = args.svd_rank if args.svd_rank is not None else args.lora_r

    peft = build_peft_model(
        model_name=args.model_name,
        training_mode=args.training_mode,
        target_modules=parsed_target_modules,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_layers=args.lora_layers,
        dtype=dtype,
        attn_implementation=args.attn_implementation,
        use_liger=args.use_liger,
        liger_flce=False,
        gradient_checkpointing=args.gradient_checkpointing,
        compile_mode=(args.compile_mode if args.compile else None),
        random_init_base=args.random_init_base,
        random_init_overrides=args.random_init_overrides,
        fused_lora=args.fused_lora,
        device=device,
        world_size=world_size,
        local_rank=local_rank,
    )
    if args.compile:
        from lora_playground.optim import enable_kernel_compile
        enable_kernel_compile()
    if args.training_mode == "lora" and args.lora_init_b != "zero":
        from lora_playground.utils import override_lora_init
        overrides = override_lora_init(peft.bare_model, args.lora_init_b)
        log_event({
            "event": "lora_init_override",
            "mode": args.lora_init_b,
            "n_layers": len(overrides),
            "delta_w0_frob_total": sum(x[1] for x in overrides),
        })
    if args.lora_init_a_rule != "none" or args.lora_init_a_scale != 1.0:
        if args.training_mode != "lora":
            raise ValueError("--lora_init_a_scale / --lora_init_a_rule are for --training_mode lora")
        if args.lora_init_a_rule in ("balanced", "whitened"):
            bad = [why for cond, why in (
                (not getattr(args, "cw_merged_fro", False), "--cw_merged_fro"),
                (args.lora_init_b != "zero", "--lora_init_b zero"),
                (args.warmup_steps != 0, "--warmup_steps 0"),
                (args.lora_plus_multiplier != 1.0, "--lora_plus_multiplier 1"),
            ) if cond]
            if bad:
                raise ValueError(f"--lora_init_a_rule {args.lora_init_a_rule} assumes " + ", ".join(bad))
    if args.lora_init_a_rule != "whitened" and (args.lora_init_a_rule != "none" or args.lora_init_a_scale != 1.0):
        from lora_playground.utils import scale_lora_init_a
        mults = scale_lora_init_a(peft.bare_model, args.lora_init_a_scale, rule=args.lora_init_a_rule, lr=args.lr)
        cs = [c for _, c in mults]
        log_event({"event": "lora_init_a_scale", "rule": args.lora_init_a_rule, "scale": args.lora_init_a_scale,
                   "n_layers": len(mults), "mult_min": min(cs), "mult_max": max(cs)})
    return peft, parsed_target_modules, svd_rank


def resolve_effective_optimizer(args):
    """(effective_optimizer, rank_constraint) for --training_mode / --optimizer."""
    if args.training_mode == "lora":
        if args.optimizer in {"svd-step-adamw", "svd-cumulative-adamw", "galore-adamw", "adam-ucv-core-lora"}:
            raise ValueError(f"{args.optimizer} requires a non-lora training_mode.")
        effective_optimizer = args.optimizer
        rank_constraint = None
    elif args.training_mode == "ucv":
        if args.optimizer != "adam-ucv-core-lora":
            raise ValueError("ucv training_mode requires --optimizer adam-ucv-core-lora.")
        effective_optimizer = "adam-ucv-core-lora"
        rank_constraint = "ucv_orthogonal_core"
    elif args.training_mode == "svd_step_oracle":
        if args.optimizer not in {"adamw", "svd-step-adamw"}:
            raise ValueError("svd_step_oracle currently supports AdamW only.")
        effective_optimizer = "svd-step-adamw"
        rank_constraint = "per_step_update"
    elif args.training_mode == "svd_cumulative_oracle":
        if args.optimizer not in {"adamw", "svd-cumulative-adamw"}:
            raise ValueError("svd_cumulative_oracle currently supports AdamW only.")
        effective_optimizer = "svd-cumulative-adamw"
        rank_constraint = "cumulative_displacement"
    else:  # galore
        if args.optimizer not in {"adamw", "galore-adamw"}:
            raise ValueError("galore training_mode requires --optimizer galore-adamw.")
        effective_optimizer = "galore-adamw"
        rank_constraint = "galore_projection"
    return effective_optimizer, rank_constraint


def _float_or_none(x):
    """argparse type: a float, or the literal 'none' (so a wrapper can render an off flag explicitly)."""
    return None if str(x).lower() == "none" else float(x)


def _str_or_none(x):
    """argparse type: a string, or None for the literal 'none'."""
    return None if str(x).lower() == "none" else str(x)


def lowrank_refresh_every_from_args(args):
    """The rank-k refresh cadence: --lowrank_refresh_every, or max(1, round(F * max_steps)) from
    --lowrank_refresh_every_frac F (the two are mutually exclusive), else 200."""
    K = getattr(args, "lowrank_refresh_every", None)
    F = getattr(args, "lowrank_refresh_every_frac", None)
    if F is None:
        return 200 if K is None else int(K)
    if K is not None:
        raise ValueError("--lowrank_refresh_every_frac and --lowrank_refresh_every are mutually exclusive")
    if not F > 0:
        raise ValueError(f"--lowrank_refresh_every_frac must be > 0 or none; got {F}")
    return max(1, int(round(F * args.max_steps)))


def rside_switch_step(args):
    """S = round(cw_rside_switch_frac * max_steps), or None when the switch is off."""
    f = getattr(args, "cw_rside_switch_frac", None)
    if f is None:
        return None
    if not 0.0 <= f <= 1.0:
        raise ValueError(f"--cw_rside_switch_frac must be in [0, 1] or none; got {f}")
    return int(round(f * args.max_steps))


def build_optimizer_from_args(args, bare_model, effective_optimizer, dense_targets, svd_rank):
    """build_optimizer with every CLI knob forwarded. Returns (optimizer, svd_niter)."""
    svd_niter = None if args.svd_niter < 0 else args.svd_niter
    if getattr(args, "head_block_base", "off") != "off" and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--head_block_base is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if getattr(args, "lowrank_floor_ref", "diag_max") != "diag_max" and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--lowrank_floor_ref is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    for flag, off in (("damped_placement", "off"), ("damped_theta_value", None), ("damped_G", None),
                      ("lowrank_floor_pq_every", 1), ("lowrank_refresh_every_frac", None),
                      ("cw_rside_whiten", "msign"), ("cw_fold_apply", False), ("cw_mfro_gram_resync", 0),
                      ("cw_mfro_s_every", 1), ("cw_stacked_state", False), ("cw_momentum_dtype", "fp32"), ("cw_step_fuse", "")):
        if getattr(args, flag, off) != off and effective_optimizer != "kl-lowrank-polar-lora":
            raise ValueError(f"--{flag} is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if getattr(args, "lowrank_refresh_core", "eigh") != "eigh" and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--lowrank_refresh_core is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if (getattr(args, "lowrank_refresh_core", "eigh") == "ns" and getattr(args, "lowrank_state", "fp32") == "compact"
            and os.environ.get("LORA_ALLOW_NS_COMPACT") != "1"):
        # bf16 sketch storage leaves the Rayleigh-Ritz core ~1.4% asymmetric and the ns core indefinite ("non-finite
        # core", crashed at B1); fp32 state keeps it <= 3e-4 and passed 1000 B1 steps / 5 refreshes
        raise ValueError("--lowrank_refresh_core ns needs --lowrank_state fp32 (compact state's bf16 sketch makes the ns "
                         "core indefinite); LORA_ALLOW_NS_COMPACT=1 overrides")
    if getattr(args, "lowrank_core_only", False) and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--lowrank_core_only is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if getattr(args, "lowrank_u_bits", 8) != 8 and (effective_optimizer != "kl-lowrank-polar-lora"
                                                    or getattr(args, "lowrank_state", "fp32") != "compact"):
        raise ValueError("--lowrank_u_bits 4 is a kl-lowrank-polar-lora --lowrank_state compact option")
    if getattr(args, "lowrank_ny_store", "dense") != "dense" and (effective_optimizer != "kl-lowrank-polar-lora"
                                                                  or getattr(args, "lowrank_state", "fp32") != "compact"):
        raise ValueError("--lowrank_ny_store resid8 is a kl-lowrank-polar-lora --lowrank_state compact option")
    if getattr(args, "lowrank_probe", "gauss") != "gauss" and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--lowrank_probe is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if getattr(args, "lowrank_sketch_stride", 1) != 1 and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--lowrank_sketch_stride is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if getattr(args, "lowrank_diag_mm", False) and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--lowrank_diag_mm is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if getattr(args, "lowrank_diag_mm_gamma", 0.9) != 0.9 and not (
            effective_optimizer == "kl-lowrank-polar-lora"
            and (getattr(args, "lowrank_diag_mm", False) or getattr(args, "lowrank_dense_shadow", False))):
        raise ValueError("--lowrank_diag_mm_gamma is a kl-lowrank-polar-lora --lowrank_diag_mm (or "
                         "--lowrank_dense_shadow) option")
    if (getattr(args, "lowrank_level_fit", False) or getattr(args, "lowrank_select", "kl") != "kl"
            or getattr(args, "lowrank_diag_fit", False) or getattr(args, "lowrank_track", "off") != "off") \
            and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError("--lowrank_level_fit / --lowrank_select / --lowrank_diag_fit / --lowrank_track are "
                         f"kl-lowrank-polar-lora options, not {effective_optimizer}'s")
    if getattr(args, "lowrank_forward_est", False) and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--lowrank_forward_est is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if getattr(args, "lowrank_dense_shadow", False) and not (
            effective_optimizer == "kl-lowrank-polar-lora" and getattr(args, "lowrank_dense_ref", False)):
        raise ValueError("--lowrank_dense_shadow is a kl-lowrank-polar-lora --lowrank_dense_ref option")
    if getattr(args, "lowrank_dense_ref", False) and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--lowrank_dense_ref is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if getattr(args, "lowrank_dense_damping", None) is not None and not (
            effective_optimizer == "kl-lowrank-polar-lora" and (getattr(args, "lowrank_dense_ref", False)
                                                                or getattr(args, "lowrank_track_dense_cos", False))):
        raise ValueError("--lowrank_dense_damping is a kl-lowrank-polar-lora --lowrank_dense_ref / "
                         "--lowrank_track_dense_cos option")
    if ((getattr(args, "lowrank_dense_damping_ref", "max") != "max" or getattr(args, "lowrank_dense_power", 1.0) != 1.0)
            and not (effective_optimizer == "kl-lowrank-polar-lora" and getattr(args, "lowrank_dense_ref", False))):
        raise ValueError("--lowrank_dense_damping_ref / --lowrank_dense_power are kl-lowrank-polar-lora "
                         "--lowrank_dense_ref options")
    if ((getattr(args, "lowrank_damping_ref", "max") != "max" or getattr(args, "lowrank_damping", None) is not None
         or getattr(args, "lowrank_fa_tail", False))
            and effective_optimizer != "kl-lowrank-polar-lora"):
        raise ValueError(f"--lowrank_damping_ref / --lowrank_damping / --lowrank_fa_tail are kl-lowrank-polar-lora "
                         f"options, not {effective_optimizer}'s")
    if getattr(args, "lowrank_dside_power", 1.0) != 1.0 and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--lowrank_dside_power is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    if getattr(args, "cw_lowp_gemms", "") and effective_optimizer != "kl-lowrank-polar-lora":
        raise ValueError(f"--cw_lowp_gemms is a kl-lowrank-polar-lora option, not {effective_optimizer}'s")
    # Pass the bare PEFT model (not DDP/compile-wrapped) so the optimizer's
    # lora_A/lora_B traversal works regardless of wrapping. The pair_state
    # tensors hold direct references to the underlying nn.Parameter objects,
    # so DDP's gradient hooks still update them in place.
    optimizer = build_optimizer(
        bare_model,
        optimizer_type=effective_optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scaled_metric=args.scaled_metric,
        lora_plus_multiplier=args.lora_plus_multiplier,
        targets=dense_targets if dense_targets else None,
        svd_rank=svd_rank if dense_targets else None,
        svd_niter=svd_niter if dense_targets else 4,
        precond_gamma=args.precond_gamma,
        precond_ema_beta=args.precond_ema_beta,
        precond_delta=args.precond_delta,
        psi_inner_iters=args.psi_inner_iters,
        psi_momentum=args.psi_momentum,
        psi_rho=args.psi_rho,
        psi_momentum_rank=args.psi_momentum_rank,
        galore_update_proj_gap=args.galore_update_proj_gap,
        galore_scale=args.galore_scale,
        muon_ns_steps=args.muon_ns_steps,
        ns_form=args.ns_form,
        muon_alpha=args.lora_alpha,
        muon_rank=args.lora_r,
        log_basic_diagnostics=args.log_basic_diagnostics,
        log_heavy_diagnostics=args.log_heavy_diagnostics,
        optim_diagnostics_every=args.optim_diagnostics_every,
        precond_refresh_every=args.precond_refresh_every,
        basis_refresh_every=args.basis_refresh_every,
        basis_max_dim=args.basis_max_dim,
        basis_min_dim=args.basis_min_dim,
        basis_freeze_spectrum=args.basis_freeze_spectrum,
        basis_split_k=args.basis_split_k,
        basis_share=args.basis_share,
        basis_sketch_rows=args.basis_sketch_rows,
        basis_nystrom_cols=args.basis_nystrom_cols,
        basis_nystrom_whiten=args.basis_nystrom_whiten,
        cw_center_stats=args.cw_center_stats,
        lowrank_rank=args.lowrank_rank,
        lowrank_oversample=args.lowrank_oversample,
        lowrank_refresh_every=(args.lowrank_refresh_every if args.lowrank_refresh_every is not None
                               else lowrank_refresh_every_from_args(args)),
        lowrank_live_spectrum=args.lowrank_live_spectrum,
        lowrank_stagger=args.lowrank_stagger,
        lowrank_refresh_warmup=args.lowrank_refresh_warmup,
        lowrank_innovation=args.lowrank_innovation,
        lowrank_state=args.lowrank_state,
        basis_rank_k=args.basis_rank_k,
        dump_query_every=args.dump_query_every,
        dump_query_dir=args.dump_query_dir,
        dump_query_pairs=args.dump_query_pairs,
        dump_stream_dir=args.dump_stream_dir,
        precond_method=args.precond_method,
        precond_delta_relative=args.precond_delta_relative,
        curvature_whitening=args.curvature_whitening,
        curvature_beta=args.curvature_beta,
        higham_compute_dtype=args.higham_compute_dtype,
        log_non_finite=args.log_non_finite,
        log_non_finite_start_step=args.log_non_finite_start_step,
        debug_optimizer_state=args.debug_optimizer_state,
        debug_optimizer_state_every=args.debug_optimizer_state_every,
        debug_optimizer_state_start_step=args.debug_optimizer_state_start_step,
        debug_snapshot_dir=args.debug_snapshot_dir,
        debug_snapshot_limit=args.debug_snapshot_limit,
        debug_abort_on_non_finite=args.debug_abort_on_non_finite,
        higham_iters=args.higham_iters,
        picard_alpha=args.picard_alpha,
        htmuon_p=args.htmuon_p,
        picard_iters_override=args.picard_iters_override,
        cw_picard_iters=args.cw_picard_iters,
        cw_nesterov=args.cw_nesterov,
        cw_no_radius=args.cw_no_radius,
        cw_no_diag_curv=args.cw_no_diag_curv,
        precond=args.precond,
        freeze_factorwise_slots=args.freeze_factorwise_slots,
        msign=args.msign,
        cw_unpinned=args.cw_unpinned,
        cw_solved_rho=args.cw_solved_rho,
        cw_fro_magnitude=args.cw_fro_magnitude,
        cw_merged_fro=args.cw_merged_fro,
        cw_merged_lora_scale=args.lora_alpha / args.lora_r,
        cw_merged_keep_split=args.cw_merged_keep_split,
        head_split_msign=args.head_split_msign,
        head_block_base=args.head_block_base,
        lowrank_floor_ref=args.lowrank_floor_ref,
        lowrank_floor_pq_every=args.lowrank_floor_pq_every,
        lowrank_dside_power=getattr(args, "lowrank_dside_power", 1.0),
        cw_lowp_gemms=getattr(args, "cw_lowp_gemms", ""),
        cw_fold_apply=getattr(args, "cw_fold_apply", False),
        cw_mfro_gram_resync=getattr(args, "cw_mfro_gram_resync", 0),
        cw_mfro_s_every=getattr(args, "cw_mfro_s_every", 1),
        cw_stacked_state=getattr(args, "cw_stacked_state", False),
        cw_momentum_dtype=getattr(args, "cw_momentum_dtype", "fp32"),
        cw_step_fuse=getattr(args, "cw_step_fuse", ""),
        cw_rside_whiten=getattr(args, "cw_rside_whiten", "msign"),
        lowrank_refresh_core=getattr(args, "lowrank_refresh_core", "eigh"),
        lowrank_sketch_stride=getattr(args, "lowrank_sketch_stride", 1),
        lowrank_diag_mm=bool(getattr(args, "lowrank_diag_mm", False)),      # forwarded both ways (True and False)
        lowrank_diag_mm_gamma=getattr(args, "lowrank_diag_mm_gamma", 0.9),
        lowrank_dense_ref=bool(getattr(args, "lowrank_dense_ref", False)),  # forwarded both ways (True and False)
        lowrank_dense_damping=getattr(args, "lowrank_dense_damping", None),
        lowrank_dense_damping_ref=getattr(args, "lowrank_dense_damping_ref", "max"),
        lowrank_dense_power=getattr(args, "lowrank_dense_power", 1.0),
        lowrank_damping_ref=getattr(args, "lowrank_damping_ref", "max"),
        lowrank_damping=getattr(args, "lowrank_damping", None),
        lowrank_fa_tail=bool(getattr(args, "lowrank_fa_tail", False)),  # forwarded both ways (True and False)
        lowrank_dense_shadow=bool(getattr(args, "lowrank_dense_shadow", False)),
        lowrank_forward_est=bool(getattr(args, "lowrank_forward_est", False)),
        lowrank_level_fit=bool(getattr(args, "lowrank_level_fit", False)),
        lowrank_select=getattr(args, "lowrank_select", "kl"),
        lowrank_level_rule=getattr(args, "lowrank_level_rule", "r1p"),
        lowrank_diag_fit=bool(getattr(args, "lowrank_diag_fit", False)),    # forwarded both ways (True and False)
        lowrank_track=getattr(args, "lowrank_track", "off"),
        lowrank_track_diag=bool(getattr(args, "lowrank_track_diag", False)),      # forwarded both ways
        lowrank_track_start=getattr(args, "lowrank_track_start", "sketch"),
        lowrank_track_floor=bool(getattr(args, "lowrank_track_floor", False)),    # forwarded both ways
        lowrank_track_rebase=bool(getattr(args, "lowrank_track_rebase", False)),  # forwarded both ways
        lowrank_track_level_one=bool(getattr(args, "lowrank_track_level_one", False)),  # forwarded both ways
        lowrank_track_u_dtype=getattr(args, "lowrank_track_u_dtype", "fp32"),
        lowrank_track_orth=getattr(args, "lowrank_track_orth", "cholqr2"),
        lowrank_track_shadow=getattr(args, "lowrank_track_shadow", "off"),
        lowrank_track_descent=bool(getattr(args, "lowrank_track_descent", False)),  # forwarded both ways
        lowrank_track_dense_cos=bool(getattr(args, "lowrank_track_dense_cos", False)),  # forwarded both ways
        lowrank_track_energy=bool(getattr(args, "lowrank_track_energy", False)),  # forwarded both ways
        lowrank_track_diag_widths=getattr(args, "lowrank_track_diag_widths", ""),
        lowrank_track_diag_widths_except=getattr(args, "lowrank_track_diag_widths_except", ""),
        lowrank_track_diag_modules=getattr(args, "lowrank_track_diag_modules", ""),
        lowrank_track_diag_modules_except=getattr(args, "lowrank_track_diag_modules_except", ""),
        lowrank_track_cand_u_dtype=getattr(args, "lowrank_track_cand_u_dtype", ""),
        damped_placement=getattr(args, "damped_placement", "off"),
        damped_theta_rule=getattr(args, "damped_theta_rule", "boundary"),
        damped_theta_value=getattr(args, "damped_theta_value", None),
        damped_G=getattr(args, "damped_G", None),
        lowrank_track_log_every=int(getattr(args, "lowrank_track_log_every", 0)),
        lowrank_level_scale=float(getattr(args, "lowrank_level_scale", 1.0)),
        lowrank_core_only=getattr(args, "lowrank_core_only", False),
        lowrank_probe=getattr(args, "lowrank_probe", "gauss"),
        lowrank_u_bits=getattr(args, "lowrank_u_bits", 8),
        lowrank_ny_store=getattr(args, "lowrank_ny_store", "dense"),
        lowrank_off_sides=getattr(args, "lowrank_off_sides", ""),
        lowrank_share=getattr(args, "lowrank_share", "off"),
        msign_precision=getattr(args, "msign_precision", "fp32"),
        dimuon_msign=getattr(args, "dimuon_msign", "vendored"),
        cw_rebalance_every=args.cw_rebalance_every,
        cw_rside_switch_step=rside_switch_step(args),
        cw_rside_estimator=args.cw_rside_estimator,
        cw_rside_direction=args.cw_rside_direction,
        cw_rside_switch_kind=args.cw_rside_switch_kind,
        cw_rside_ramp_steps=args.cw_rside_ramp_steps,
        cw_step_schedule=args.cw_step_schedule,
        cw_factor_a=args.cw_factor_a,
        cw_factor_b=args.cw_factor_b,
        dms_split=args.dms_split,
        dms_w=args.dms_w,
        dms_balance_gain=args.dms_balance_gain,
        rdinv_variant=args.rdinv_variant,
        rdinv_delta=args.rdinv_delta,
        cw_metric_init=args.cw_metric_init,
        dump_pre_polar_dir=args.dump_pre_polar_dir,
        dump_pre_polar_every=args.dump_pre_polar_every,
        dump_pre_polar_pairs=args.dump_pre_polar_pairs,
        dump_pre_polar_max_pairs=args.dump_pre_polar_max_pairs,
        anderson_m=args.anderson_m,
        anderson_reg=args.anderson_reg,
        soap_beta=args.soap_beta,
        soap_refresh_every=args.soap_refresh_every,
        polar_norm_dir=args.polar_norm_dir,
        polar_sigma_power=args.polar_sigma_power,
        polar_method=args.polar_method,
        polar_core_remix_alpha=args.polar_core_remix_alpha,
        ssc_c=args.ssc_c,
        ssc_nsteps=args.ssc_nsteps,
        ssc_kappa=args.ssc_kappa,
        ssc_kappa_refresh_every=args.ssc_kappa_refresh_every,
        ssc_kappa_warmup_steps=args.ssc_kappa_warmup_steps,
        ssc_kappa_solver=args.ssc_kappa_solver,
        ssc_kappa_bisect_iters=args.ssc_kappa_bisect_iters,
        ssc_kappa_bisect_mode=args.ssc_kappa_bisect_mode,
        ssc_kappa_bisect_nsteps_eval=args.ssc_kappa_bisect_nsteps_eval,
        ssc_kappa_cache_share_picard=args.ssc_kappa_cache_share_picard,
        ssc_kappa_cache_ema_beta=args.ssc_kappa_cache_ema_beta,
        ssc_kappa_cross_group_eigvalsh=args.ssc_kappa_cross_group_eigvalsh,
        ssc_kappa_diagnose_eigvalsh=args.ssc_kappa_diagnose_eigvalsh,
        ssc_kappa_diagnose_start_step=args.ssc_kappa_diagnose_start_step,
        ssc_kappa_diag_ema_beta=args.ssc_kappa_diag_ema_beta,
        beta1=args.beta1,
        beta2=args.beta2,
    )
    if rside_switch_step(args) is not None and getattr(optimizer, "cw_rside_switch_step", None) is None:
        raise ValueError(f"--cw_rside_switch_frac is not supported by {type(optimizer).__name__}")
    if ((args.cw_rside_estimator, args.cw_rside_direction, args.cw_rside_switch_kind, args.cw_rside_ramp_steps)
            != (None, None, "both", 0) and not getattr(optimizer, "_rside_decoupled", False)):
        raise ValueError(f"--cw_rside_estimator/direction/switch_kind/ramp_steps not supported by "
                         f"{type(optimizer).__name__}")
    # --msign_precision / --dimuon_msign reach only optimizers that read them; anything else would run fp32 silently
    if getattr(args, "dimuon_msign", "vendored") != "vendored" and effective_optimizer != "dimuon-lora":
        raise ValueError(f"--dimuon_msign is a dimuon-lora option, not {effective_optimizer}'s")
    if getattr(optimizer, "msign_precision", "fp32") != getattr(args, "msign_precision", "fp32"):
        raise ValueError(f"--msign_precision {args.msign_precision} does not reach {type(optimizer).__name__} "
                         "(curvature-whiten paired PolarExpress msign, or dimuon-lora --dimuon_msign gram)")
    note_inert_refresh_flag(args, optimizer)
    return optimizer, svd_niter


def note_inert_refresh_flag(args, optimizer):
    """Print one line when --precond_refresh_every is set but cannot act: on the curvature-whiten
    family it gates only the precond_method='eigh' eigenbasis refresh (optim.py, the
    `self.precond_method == "eigh" and (` gate in CurvatureWhitenLoRA.step), so under gram_ns /
    higham it is inert. Informational only: the run is unchanged. Returns the message or None."""
    from .optim import CurvatureWhitenLoRA
    K = getattr(args, "precond_refresh_every", 1)
    if (K == 1 or not isinstance(optimizer, CurvatureWhitenLoRA)
            or getattr(optimizer, "precond_method", "eigh") == "eigh"):
        return None
    msg = (f"[note] --precond_refresh_every {K} has no effect on {type(optimizer).__name__} with "
           f"precond_method={optimizer.precond_method!r} (it gates only the 'eigh' eigenbasis refresh)")
    if getattr(optimizer, "lowrank_refresh_every", None) is not None:
        msg += f"; the Nystrom rank-k refresh cadence is --lowrank_refresh_every {optimizer.lowrank_refresh_every}"
    print(msg, flush=True)
    return msg


def hold_power_lambda(step, *, max_steps, hold_frac, decay_power, warmup_steps=0):
    """lr multiplier of the hold_power schedule at scheduler step `step` (0-indexed, the
    step whose update uses it): 1 for step < H = hold_frac * max_steps, then
    (1 - u)^decay_power with u = (step - H) / (max_steps - H); 0 at and after max_steps.
    warmup_steps W > 0 multiplies by min(1, (step + 1) / W), the linear ramp t / W over update t = step + 1
    that schedule_free's --sf_warmup_steps uses; W = 0 returns the schedule above unchanged."""
    H = hold_frac * max_steps
    if step < H:
        lam = 1.0
    else:
        u = (step - H) / max(max_steps - H, 1e-12)
        lam = max(0.0, 1.0 - u) ** decay_power
    if warmup_steps > 0:
        lam *= min(1.0, (step + 1) / warmup_steps)
    return lam


def validate_schedule_args(args):
    """hold_frac / decay_power belong to lr_scheduler_type=hold_power only, and it needs both."""
    hp = args.lr_scheduler_type == "hold_power"
    given = [n for n in ("hold_frac", "decay_power") if getattr(args, n, None) is not None]
    if hp:
        missing = [n for n in ("hold_frac", "decay_power") if getattr(args, n, None) is None]
        if missing:
            raise ValueError(f"--lr_scheduler_type hold_power requires --{' --'.join(missing)}")
        if not 0.0 <= args.hold_frac < 1.0 or args.decay_power <= 0:
            raise ValueError("hold_power needs 0 <= hold_frac < 1 and decay_power > 0")
        if not 0 <= args.warmup_steps < args.max_steps:
            raise ValueError("hold_power --warmup_steps must be in [0, max_steps)")
    elif given:
        raise ValueError(f"--{' --'.join(given)} only apply to --lr_scheduler_type hold_power")


def damped_theta_event(rec):
    """A refresh's damped_theta record with per-module summaries of θ̃ (polon units, = θ₀/max_j T_jj; θ₀/(ℓ max_j T_jj)
    under lowrank_track="oi", the side record's "level" ℓ) and θ̃/δ:
    module key "<leaf module>.<side>" (e.g. "q_proj.A"), median / min / max over layers; per-side lists kept."""
    import statistics
    by = {}
    for x in rec["sides"]:
        parts = [q.split("[")[0] for q in x["pair"].split(".")]
        leaf = next((q for q in reversed(parts) if q.endswith("_proj")), parts[-1])
        by.setdefault(f"{leaf}.{x['side']}", []).append(x)
    mods = {k: {"theta_median": statistics.median(v["theta"] for v in xs),
                "theta_over_delta_median": statistics.median(v["theta_over_delta"] for v in xs),
                "theta_over_delta_min": min(v["theta_over_delta"] for v in xs),
                "theta_over_delta_max": max(v["theta_over_delta"] for v in xs),
                "n": len(xs)} for k, xs in sorted(by.items())}
    on = [x["theta_over_delta"] for x in rec["sides"] if x["theta"] > 0]
    return {**{k: v for k, v in rec.items() if k != "sides"}, "modules": mods,
            "theta_over_delta_median": statistics.median(on) if on else 0.0, "sides_active": len(on),
            "sides": rec["sides"]}


def damped_attach(optimizer, scheduler, args, *, world_size):
    """--damped_placement: hand the optimizer the schedule's learning-rate sum over the run, Σ_{t<max_steps} η(t)
    (the step at counter t runs at the scheduler's t-th value), which the boundary rule's S = ρ_p Σ η needs."""
    if getattr(optimizer, "damped_placement", "off") == "off":
        return
    if world_size != 1:
        raise ValueError("--damped_placement counts loss-bearing tokens per rank; multi-rank runs are not supported")
    lams = getattr(scheduler, "lr_lambdas", None)
    if not lams:
        raise ValueError("--damped_placement needs a LambdaLR-style scheduler (lr_lambdas) to sum the schedule")
    base = float(scheduler.base_lrs[0])
    optimizer.damped_lr_sum = base * math.fsum(float(lams[0](t)) for t in range(int(args.max_steps)))


def build_scheduler(args, optimizer):
    """LR scheduler over args.max_steps."""
    validate_schedule_args(args)
    if args.lr_scheduler_type == "hold_power":
        import functools
        return torch.optim.lr_scheduler.LambdaLR(optimizer, functools.partial(
            hold_power_lambda, max_steps=args.max_steps, hold_frac=args.hold_frac,
            decay_power=args.decay_power, warmup_steps=args.warmup_steps))
    return get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )


def build_config_event(args, *, attempt, optimizer, effective_optimizer, rank_constraint, device, use_bf16,
                       train_dataset, eval_dataset, bare_model, liger_applied, dense_targets, ucv_target_names,
                       parsed_target_modules, svd_rank, svd_niter, world_size, docs_per_slot_mean):
    """The run's `config` event payload (logged once at startup)."""
    _attempt = attempt
    dirty_state = git_dirty_state()
    _semantic_revisions = semantic_revisions(
        optimizer,
        {"data_pipeline_version": args.data_pipeline_version},
    )
    _git_commit = git_commit() or "unavailable"
    _optimizer_provenance = _optimizer_provenance_fields(
        optimizer_name=effective_optimizer,
        optimizer=optimizer,
        semantic_revision=_semantic_revisions["optimizer_impl"],
        implementation_revision=_git_commit,
    )
    return (
        {
            "event": "config",
            **_attempt,
            "semantic_revisions": _semantic_revisions,
            # Scalar projections keep semantic revisions visible to existing
            # dedup/series identity code, which deliberately ignores nested
            # config blocks. The bounded dict above remains the lineage API.
            "optimizer_impl_revision": _semantic_revisions["optimizer_impl"],
            "measurement_semantics_revision": _semantic_revisions["measurement"],
            "command": " ".join(shlex.quote(arg) for arg in sys.argv),
            "git_commit": _git_commit,
            # Recorded provenance, never an admission or attestation gate.
            "git_dirty": dirty_state["git_dirty"],
            "git_status": dirty_state["git_status"],
            "device": str(device),
            "training_mode": args.training_mode,
            "optimizer": effective_optimizer,
            "requested_optimizer": args.optimizer,
            **_optimizer_provenance,
            "model_name": args.model_name,
            "dataset_name": args.dataset_name if not args.train_file else "json",
            "train_file": args.train_file,
            "eval_file": args.eval_file,
            "data_dir": args.data_dir,
            "train_samples": len(train_dataset),
            "eval_samples": len(eval_dataset),
            "max_seq_length": args.max_seq_length,
            "lora_r": args.lora_r,
            "svd_rank": svd_rank if dense_targets else None,
            "rank_constraint": rank_constraint,
            "target_module_count": len(dense_targets) if dense_targets else len(ucv_target_names),
            "target_module_names": (
                [target.name for target in dense_targets] if dense_targets else ucv_target_names
            ),
            "svd_projection": ("exact" if svd_niter is None else f"randomized_niter{svd_niter}") if dense_targets else None,
            "exclude_lm_head_from_all_linear": (
                bool(dense_targets and parsed_target_modules == "all-linear")
                or bool(ucv_target_names and parsed_target_modules == "all-linear")
            ),
            "lr": args.lr,
            "lora_plus_multiplier": args.lora_plus_multiplier,
            "max_steps": args.max_steps,
            "eval_every": args.eval_every,
            "seed": args.seed,
            "bf16": use_bf16,
            "tf32": device.type == "cuda" and not args.no_tf32,
            "compile": args.compile,
            "merged_step_every": args.merged_step_every,
            "factor_geom_log": args.factor_geom_log,
            "merged_step_spectrum": args.merged_step_spectrum,
            "loss_delta_probe_batches": args.loss_delta_probe_batches,
            "loss_delta_probe_fp32": args.loss_delta_probe_fp32,
            "compile_mode": args.compile_mode,
            "attn_implementation": getattr(bare_model.config, "_attn_implementation",
                                           args.attn_implementation),
            "liger_family": liger_applied,
            "world_size": world_size,
            "global_batch_size": args.batch_size * args.grad_accum_steps * world_size,
            "per_rank_batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "data_pipeline_version": args.data_pipeline_version,
            "docs_per_slot_mean": docs_per_slot_mean,
            "profile_steps": args.profile_steps,
            "picard_alpha": args.picard_alpha,
            "picard_iters_override": args.picard_iters_override,
            # EFFECTIVE values, read off the BUILT optimizer (not args.*): some
            # branches drop a flag (a hardcoded literal or omitted kwarg), so logging
            # the CLI arg records a value the optimizer never used — the beta1 lie
            # class. getattr(optimizer, attr, args.*) makes the config event
            # self-truthing; the args fallback covers optimizers without the attr.
            "cw_picard_iters": getattr(optimizer, "cw_picard_iters", args.cw_picard_iters),
            "cw_nesterov": getattr(optimizer, "cw_nesterov", args.cw_nesterov),
            "cw_no_radius": getattr(optimizer, "cw_no_radius", args.cw_no_radius),
            "cw_no_diag_curv": getattr(optimizer, "cw_no_diag_curv", args.cw_no_diag_curv),
            # Record the RESOLVED branch, not the CLI value: `precond=None` means
            # "inherit the optimizer spec", so args.precond alone would log None
            # for every default run and lose which of the three actually ran.
            "precond": getattr(optimizer, "precond", args.precond),
            "freeze_factorwise_slots": getattr(
                optimizer, "freeze_factorwise_slots", args.freeze_factorwise_slots),
            "msign": getattr(optimizer, "msign", args.msign),
            "cw_unpinned": getattr(optimizer, "cw_unpinned", args.cw_unpinned),
            "cw_solved_rho": getattr(optimizer, "cw_solved_rho", args.cw_solved_rho),
            "cw_fro_magnitude": getattr(optimizer, "cw_fro_magnitude", args.cw_fro_magnitude),
            "cw_merged_fro": getattr(optimizer, "cw_merged_fro", args.cw_merged_fro),
            "cw_merged_keep_split": getattr(optimizer, "cw_merged_keep_split", args.cw_merged_keep_split),
            "head_split_msign": getattr(optimizer, "head_split_msign", args.head_split_msign),
            "head_block_base": getattr(optimizer, "head_block_base", args.head_block_base),
            "lowrank_floor_ref": getattr(optimizer, "lowrank_floor_ref", args.lowrank_floor_ref),
            "lowrank_floor_pq_every": getattr(optimizer, "lowrank_floor_pq_every", args.lowrank_floor_pq_every),
            "lowrank_dside_power": getattr(optimizer, "lowrank_dside_power", getattr(args, "lowrank_dside_power", 1.0)),
            "cw_lowp_gemms": getattr(optimizer, "cw_lowp_gemms", getattr(args, "cw_lowp_gemms", "")),
            "cw_fold_apply": getattr(optimizer, "cw_fold_apply", getattr(args, "cw_fold_apply", False)),
            "cw_mfro_gram_resync": getattr(optimizer, "cw_mfro_gram_resync", getattr(args, "cw_mfro_gram_resync", 0)),
            "cw_mfro_s_every": getattr(optimizer, "cw_mfro_s_every", getattr(args, "cw_mfro_s_every", 1)),
            "cw_stacked_state": getattr(optimizer, "cw_stacked_state", getattr(args, "cw_stacked_state", False)),
            "cw_momentum_dtype": getattr(optimizer, "cw_momentum_dtype", getattr(args, "cw_momentum_dtype", "fp32")),
            "cw_step_fuse": getattr(optimizer, "cw_step_fuse", getattr(args, "cw_step_fuse", "")),
            "dimuon_stacked_state": bool(getattr(args, "dimuon_stacked_state", False)),
            "dimuon_fused_step": bool(getattr(args, "dimuon_fused_step", False)),
            "dimuon_fused_v2": bool(getattr(args, "dimuon_fused_v2", False)),
            "dimuon_fused_h2": getattr(args, "dimuon_fused_h2", ""),
            "cw_rside_whiten": getattr(optimizer, "cw_rside_whiten", args.cw_rside_whiten),
            "lowrank_refresh_core": getattr(optimizer, "lowrank_refresh_core", getattr(args, "lowrank_refresh_core", "eigh")),
            "lowrank_sketch_stride": getattr(optimizer, "lowrank_sketch_stride", getattr(args, "lowrank_sketch_stride", 1)),
            "lowrank_core_only": getattr(optimizer, "lowrank_core_only", getattr(args, "lowrank_core_only", False)),
            "lowrank_diag_mm": getattr(optimizer, "lowrank_diag_mm", getattr(args, "lowrank_diag_mm", False)),
            "lowrank_diag_mm_gamma": getattr(optimizer, "lowrank_diag_mm_gamma",
                                             getattr(args, "lowrank_diag_mm_gamma", 0.9)),
            "lowrank_dense_ref": getattr(optimizer, "lowrank_dense_ref", getattr(args, "lowrank_dense_ref", False)),
            "lowrank_dense_damping": getattr(optimizer, "lowrank_dense_damping",
                                             getattr(args, "lowrank_dense_damping", None)),
            "lowrank_dense_damping_ref": getattr(optimizer, "lowrank_dense_damping_ref",
                                                 getattr(args, "lowrank_dense_damping_ref", "max")),
            "lowrank_dense_power": getattr(optimizer, "lowrank_dense_power",
                                           getattr(args, "lowrank_dense_power", 1.0)),
            "lowrank_damping_ref": getattr(optimizer, "lowrank_damping_ref",
                                           getattr(args, "lowrank_damping_ref", "max")),
            "lowrank_damping": getattr(optimizer, "lowrank_damping", getattr(args, "lowrank_damping", None)),
            "lowrank_fa_tail": getattr(optimizer, "lowrank_fa_tail", getattr(args, "lowrank_fa_tail", False)),
            "lowrank_dense_shadow": getattr(optimizer, "lowrank_dense_shadow",
                                            getattr(args, "lowrank_dense_shadow", False)),
            "lowrank_forward_est": getattr(optimizer, "lowrank_forward_est",
                                           getattr(args, "lowrank_forward_est", False)),
            "lowrank_level_fit": getattr(optimizer, "lowrank_level_fit", getattr(args, "lowrank_level_fit", False)),
            "lowrank_select": getattr(optimizer, "lowrank_select", getattr(args, "lowrank_select", "kl")),
            "lowrank_level_rule": getattr(optimizer, "lowrank_level_rule", getattr(args, "lowrank_level_rule", "r1p")),
            "lowrank_diag_fit": getattr(optimizer, "lowrank_diag_fit", getattr(args, "lowrank_diag_fit", False)),
            "lowrank_track": getattr(optimizer, "lowrank_track", getattr(args, "lowrank_track", "off")),
            "lowrank_track_diag": getattr(optimizer, "lowrank_track_diag", getattr(args, "lowrank_track_diag", False)),
            "lowrank_track_floor": getattr(optimizer, "lowrank_track_floor",
                                           getattr(args, "lowrank_track_floor", False)),
            "lowrank_track_u_dtype": getattr(optimizer, "lowrank_track_u_dtype",
                                             getattr(args, "lowrank_track_u_dtype", "fp32")),
            "lowrank_track_orth": getattr(optimizer, "lowrank_track_orth",
                                          getattr(args, "lowrank_track_orth", "cholqr2")),
            "lowrank_track_rebase": getattr(optimizer, "lowrank_track_rebase",
                                            getattr(args, "lowrank_track_rebase", False)),
            "lowrank_track_level_one": getattr(optimizer, "lowrank_track_level_one",
                                               getattr(args, "lowrank_track_level_one", False)),
            "lowrank_track_shadow": getattr(optimizer, "lowrank_track_shadow",
                                            getattr(args, "lowrank_track_shadow", "off")),
            "lowrank_track_descent": getattr(optimizer, "lowrank_track_descent",
                                             getattr(args, "lowrank_track_descent", False)),
            "lowrank_track_dense_cos": getattr(optimizer, "lowrank_track_dense_cos",
                                               getattr(args, "lowrank_track_dense_cos", False)),
            "lowrank_track_energy": getattr(optimizer, "lowrank_track_energy",
                                            getattr(args, "lowrank_track_energy", False)),
            "lowrank_track_diag_widths": getattr(optimizer, "lowrank_track_diag_widths",
                                                 getattr(args, "lowrank_track_diag_widths", "")),
            "lowrank_track_diag_widths_except": getattr(optimizer, "lowrank_track_diag_widths_except",
                                                        getattr(args, "lowrank_track_diag_widths_except", "")),
            "lowrank_track_diag_modules": getattr(optimizer, "lowrank_track_diag_modules",
                                                  getattr(args, "lowrank_track_diag_modules", "")),
            "lowrank_track_diag_modules_except": getattr(optimizer, "lowrank_track_diag_modules_except",
                                                         getattr(args, "lowrank_track_diag_modules_except", "")),
            "lowrank_track_cand_u_dtype": getattr(optimizer, "lowrank_track_cand_u_dtype",
                                                  getattr(args, "lowrank_track_cand_u_dtype", "")),
            "damped_placement": getattr(optimizer, "damped_placement", getattr(args, "damped_placement", "off")),
            "damped_theta_rule": getattr(optimizer, "damped_theta_rule", getattr(args, "damped_theta_rule",
                                                                                   "boundary")),
            "damped_theta_value": getattr(optimizer, "damped_theta_value", getattr(args, "damped_theta_value", None)),
            "damped_G": getattr(optimizer, "damped_G", getattr(args, "damped_G", None)),
            "lowrank_track_start": getattr(optimizer, "lowrank_track_start",
                                           getattr(args, "lowrank_track_start", "sketch")),
            "lowrank_track_log_every": getattr(optimizer, "lowrank_track_log_every",
                                               getattr(args, "lowrank_track_log_every", 0)),
            "lowrank_level_scale": getattr(optimizer, "lowrank_level_scale", getattr(args, "lowrank_level_scale", 1.0)),
            "lowrank_probe": getattr(optimizer, "lowrank_probe", getattr(args, "lowrank_probe", "gauss")),
            "lowrank_u_bits": getattr(optimizer, "lowrank_u_bits", getattr(args, "lowrank_u_bits", 8)),
            "lowrank_ny_store": getattr(optimizer, "lowrank_ny_store", getattr(args, "lowrank_ny_store", "dense")),
            "lowrank_off_sides": getattr(optimizer, "lowrank_off_sides", getattr(args, "lowrank_off_sides", "")),
            "lowrank_share": getattr(optimizer, "lowrank_share", getattr(args, "lowrank_share", "off")),
            "msign_precision": getattr(optimizer, "msign_precision", args.msign_precision),
            "dimuon_msign": args.dimuon_msign,
            "cw_rebalance_every": getattr(optimizer, "cw_rebalance_every", args.cw_rebalance_every),
            "cw_rside_switch_frac": args.cw_rside_switch_frac,
            "cw_rside_switch_step": getattr(optimizer, "cw_rside_switch_step", rside_switch_step(args)),
            "cw_rside_estimator": args.cw_rside_estimator,
            "cw_rside_direction": args.cw_rside_direction,
            "cw_rside_switch_kind": args.cw_rside_switch_kind,
            "cw_rside_ramp_steps": args.cw_rside_ramp_steps,
            "eval_extra_steps": args.eval_extra_steps,
            "resume_branch": args.resume_branch,
            "cw_step_schedule": getattr(optimizer, "cw_step_schedule", args.cw_step_schedule),
            "cw_factor_a": getattr(optimizer, "cw_factor_a", args.cw_factor_a),
            "cw_factor_b": getattr(optimizer, "cw_factor_b", args.cw_factor_b),
            "dms_split": getattr(optimizer, "split", args.dms_split),
            "dms_w": getattr(optimizer, "w", args.dms_w),
            "dms_balance_gain": getattr(optimizer, "balance_gain", args.dms_balance_gain),
            "anderson_m": args.anderson_m,
            "anderson_reg": args.anderson_reg,
            "soap_beta": args.soap_beta,
            "soap_refresh_every": args.soap_refresh_every,
            "polar_norm_dir": args.polar_norm_dir,
            "polar_sigma_power": args.polar_sigma_power,
            "polar_method": args.polar_method,
            "ssc_c": args.ssc_c,
            "ssc_nsteps": args.ssc_nsteps,
            "ssc_kappa": args.ssc_kappa,
            "ssc_kappa_refresh_every": args.ssc_kappa_refresh_every,
            "ssc_kappa_warmup_steps": args.ssc_kappa_warmup_steps,
            "ssc_kappa_solver": args.ssc_kappa_solver,
            "ssc_kappa_bisect_iters": args.ssc_kappa_bisect_iters,
            "ssc_kappa_bisect_mode": args.ssc_kappa_bisect_mode,
            "ssc_kappa_bisect_nsteps_eval": args.ssc_kappa_bisect_nsteps_eval,
            "ssc_kappa_cache_share_picard": args.ssc_kappa_cache_share_picard,
            "ssc_kappa_cache_ema_beta": args.ssc_kappa_cache_ema_beta,
            "ssc_kappa_cross_group_eigvalsh": args.ssc_kappa_cross_group_eigvalsh,
            "ssc_kappa_diagnose_eigvalsh": args.ssc_kappa_diagnose_eigvalsh,
            "ssc_kappa_diagnose_start_step": args.ssc_kappa_diagnose_start_step,
            "ssc_kappa_diag_ema_beta": args.ssc_kappa_diag_ema_beta,
            "log_non_finite_start_step": args.log_non_finite_start_step,
            "debug_optimizer_state_start_step": args.debug_optimizer_state_start_step,
            "polar_core_remix_alpha": args.polar_core_remix_alpha,
            # EFFECTIVE (off the built optimizer) — see the cw_* note above. beta1
            # was hardcoded 0.9 in the curvature-whiten branches and 0.95 in
            # muon-coupled-core while args said otherwise; precond_delta is hardcoded
            # 1e-6 in the lin/scaled/coupled-core families; curvature_whitening is
            # dropped by every AdamPolarProductLoRA branch except chord-tight-clean.
            "beta1": getattr(optimizer, "beta1", args.beta1),
            "beta2": getattr(optimizer, "beta2", args.beta2),
            "lora_init_b": args.lora_init_b,
            "lora_init_a_scale": args.lora_init_a_scale,
            "lora_init_a_rule": args.lora_init_a_rule,
            "lora_init_a_whiten_norm": args.lora_init_a_whiten_norm,
            "precond_delta": getattr(optimizer, "delta", args.precond_delta),
            "precond_delta_relative": getattr(optimizer, "precond_delta_relative", args.precond_delta_relative),
            "curvature_whitening": getattr(optimizer, "curvature_whitening", args.curvature_whitening),
            "curvature_beta": args.curvature_beta,
            # Diagnostics flags under canonical names. The loader's read-side
            # alias chain (log_optim_diagnostics → log_basic_diagnostics,
            # log_diagnostics → log_basic_diagnostics, diagnostics_every →
            # optim_diagnostics_every) exists only for legacy cfgs; new
            # runs always emit these canonical keys.
            "diagnostics": {
                "basic": bool(args.log_basic_diagnostics),
                "heavy": bool(args.log_heavy_diagnostics),
                "every": int(args.optim_diagnostics_every),
                "heldout_probe": bool(args.optim_heldout_probe),
                "heldout_probe_batches": int(args.optim_heldout_probe_batches),
                "heldout_probe_exit": bool(args.optim_heldout_probe_exit),
                "heldout_identity_scale": args.optim_heldout_identity_scale,
                "small_slot_microbatch_probe": bool(
                    args.optim_small_slot_microbatch_probe),
            },
            # Future-proofing: blanket dump of every CLI flag so analysis
            # never has to wait for a manual cfg event update when a new
            # flag is added. Named fields above remain for backward compat.
            "_cli_args": {k: v for k, v in vars(args).items()
                          if not k.startswith("_") and not callable(v)},
        }
    )


def override_resumed_lr(optimizer, scheduler, lr):
    """--resume_override_lr: replace the lr that load_checkpoint restored. Returns the checkpoint lrs."""
    # load_checkpoint restored the checkpoint's lr into optimizer.param_groups
    # (pytorch_state) and the scheduler's base_lrs; replace both with `lr`.
    checkpoint_lrs = sorted({float(g["lr"]) for g in optimizer.param_groups})
    for g in optimizer.param_groups:
        g["lr"] = lr
        g["initial_lr"] = lr
    if scheduler is not None and hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [lr] * len(scheduler.base_lrs)
        if getattr(scheduler, "_last_lr", None) is not None:
            scheduler._last_lr = [lr] * len(scheduler._last_lr)
    return checkpoint_lrs


def branch_decay_scheduler(optimizer, scheduler, *, parent_step, decay_steps, max_steps):
    """--branch_decay_steps: after a resume, replace the remaining lr schedule by a linear decay to 0.

    The decay starts from the lr the parent schedule would use at step parent_step+1 (the restored
    scheduler's last lr, per param group) and has HF 'linear' semantics over L = decay_steps steps:
    step parent_step+j (j = 1..L) uses lr0·(L−j+1)/L, and the lr after the last step is 0.
    Optimizer state is untouched. Returns (new_scheduler, branch_event)."""
    if decay_steps < 1:
        raise ValueError(f"--branch_decay_steps must be >= 1, got {decay_steps}")
    if max_steps != parent_step + decay_steps:
        raise ValueError(
            f"--branch_decay_steps {decay_steps}: --max_steps must equal checkpoint step + L = "
            f"{parent_step} + {decay_steps} = {parent_step + decay_steps}, got {max_steps} "
            "(a branch resumes only from its parent's checkpoint)")
    lr0 = [float(x) for x in scheduler.get_last_lr()]
    if len(lr0) != len(optimizer.param_groups):
        raise ValueError(f"scheduler has {len(lr0)} lrs, optimizer {len(optimizer.param_groups)} groups")
    for g, lr in zip(optimizer.param_groups, lr0):
        g["lr"] = lr
        g["initial_lr"] = lr                     # LambdaLR's base_lrs come from initial_lr
    L = int(decay_steps)
    new_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda k: max(0.0, (L - k) / L))
    got = [float(x) for x in new_scheduler.get_last_lr()]
    if got != lr0:
        raise AssertionError(f"branch scheduler starts at {got}, expected the parent's {lr0}")
    return new_scheduler, {
        "event": "branch_decay",
        "parent_step": int(parent_step),
        "decay_steps": L,
        "max_steps": int(max_steps),
        "lr_start": lr0,
    }


def make_eval_payload(*, step, start_step, step_loss, step_tokens, eval_loss, total_tokens, start_tokens,
                      train_elapsed, eval_sec, resume_segment, lr, device, mfu_n_params, mfu_peak_tflops,
                      mfu_flops_per_token_per_param):
    """The `eval` event payload. `start_tokens` is total_tokens at segment start (the resumed count, else 0)."""
    peak_memory_mb = None
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated() / 1024**2
    # MFU diagnostic: 6·N·T / (step_time × peak_TFLOPS). Computed
    # over the cumulative train window so transient stalls don't
    # spike a single number. Skipped on CPU (no peak FLOPs to
    # divide by) or when peak lookup failed (unknown GPU). On
    # contended GPUs the number is meaningless — only trust under
    # exclusive allocation.
    # Use post-resume segment counters so MFU reflects current
    # throughput, not "ratio of segment-elapsed to absolute-step".
    _seg_steps_for_mfu = step - start_step + 1
    _seg_tokens_for_mfu = total_tokens - start_tokens
    mean_step_time = train_elapsed / max(_seg_steps_for_mfu, 1)
    mean_tokens_per_step = _seg_tokens_for_mfu / max(_seg_steps_for_mfu, 1)
    if device.type == "cuda" and mfu_peak_tflops is not None:
        mfu = compute_mfu(
            n_params=mfu_n_params,
            tokens_per_step=int(mean_tokens_per_step),
            step_time_sec=mean_step_time,
            peak_tflops=mfu_peak_tflops,
            flops_per_token_per_param=mfu_flops_per_token_per_param,
        )
    else:
        mfu = None
    # `train_elapsed_sec` and `tokens_per_sec` reflect the
    # POST-RESUME segment only (timer starts at loop entry). For
    # cumulative wall, subscribe to per-resume segments via
    # `resume_segment` + the loader's stitching.
    segment_tokens = total_tokens - start_tokens
    return {
        "event": "eval",
        "step": step,
        "train_loss": step_loss / max(step_tokens, 1),
        "eval_loss": eval_loss,
        "tokens": total_tokens,
        "train_elapsed_sec": train_elapsed,
        "eval_sec": eval_sec,
        "tokens_per_sec": segment_tokens / max(train_elapsed, 1e-9),
        "resume_segment": resume_segment,
        "peak_memory_mb": peak_memory_mb,
        "lr": lr,
        "mfu": mfu,
        "mfu_peak_tflops": mfu_peak_tflops,
        "mfu_n_params": mfu_n_params,
        "mfu_flops_per_token_per_param": mfu_flops_per_token_per_param,
    }


def main():
    args = make_parser().parse_args()
    if args.lowrank_rank is None:        # k = r default, resolved before the config event is logged
        args.lowrank_rank = args.lora_r
    args.lowrank_refresh_every = lowrank_refresh_every_from_args(args)   # likewise (200, or from the frac)
    if args.freeze_factorwise_slots and args.resume_from is None:
        raise ValueError("--freeze_factorwise_slots requires --resume_from.")
    validate_schedule_args(args)         # fail before the model load, not at build_scheduler
    from lora_playground import schedule_free
    schedule_free.validate_args(args)
    resume_replay_original_dataloader = _resume_replays_original_dataloader(args)
    resume_restore_rng_state = _resume_restores_rng_state(args)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    set_seed(args.seed)

    # Initialize the distributed process group if launched under torchrun /
    # SLURM with WORLD_SIZE > 1. No-op otherwise (single-GPU back-compat).
    rank, world_size, local_rank = init_distributed()

    # If --global_batch_size is set, derive grad_accum_steps so that
    # batch_size × grad_accum × world_size == global_batch_size. The per-rank
    # batch_size keeps its CLI value (sized to fit GPU memory); grad_accum is
    # the lever we adjust to hit the target global batch.
    if args.global_batch_size is not None:
        denom = args.batch_size * world_size
        if args.global_batch_size % denom != 0:
            raise ValueError(
                f"--global_batch_size {args.global_batch_size} is not divisible "
                f"by per-rank batch_size {args.batch_size} × world_size "
                f"{world_size} = {denom}. Adjust --batch_size or "
                f"--global_batch_size so they divide cleanly."
            )
        derived_accum = args.global_batch_size // denom
        if derived_accum < 1:
            raise ValueError(
                f"--global_batch_size {args.global_batch_size} is smaller than "
                f"per-rank batch_size {args.batch_size} × world_size "
                f"{world_size} = {denom}; cannot derive a positive "
                f"grad_accum_steps."
            )
        args.grad_accum_steps = derived_accum

    if args.debug_higham_residual:
        from lora_playground import utils as _utils
        _utils.HIGHAM_DEBUG["enabled"] = True

    device, use_bf16, dtype = resolve_device(args, world_size, local_rank)

    tokenizer, train_dataset, eval_dataset, docs_per_slot_mean = load_datasets(args)

    check_single_pass(args, train_dataset, world_size, docs_per_slot_mean)

    train_loader, eval_loader, train_sampler = build_loaders(
        args, train_dataset, eval_dataset, tokenizer,
        device=device, use_bf16=use_bf16, world_size=world_size, rank=rank)

    peft, parsed_target_modules, svd_rank = build_model(
        args, device=device, dtype=dtype, world_size=world_size, local_rank=local_rank)
    bare_model = peft.bare_model
    model = peft.train_model
    if args.lora_init_a_rule == "whitened":
        from lora_playground.init_whiten import whitened_a_init
        # iter(eval_loader) draws its base seed from the global RNG: snapshot before it so every init arm consumes
        # the same random numbers (whitened_a_init restores its own draws too)
        _rng_cpu = torch.get_rng_state()
        _rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        wb = []
        for b in eval_loader:
            wb.append(batch_to_device(b, device))
            if len(wb) >= args.lora_init_a_batches:
                break
        winfo = whitened_a_init(bare_model, wb, [count_tokens(b) for b in wb], lr=args.lr,
                                delta=args.precond_delta, k=args.lora_init_a_scale,
                                norm=args.lora_init_a_whiten_norm)
        cs = sorted(x[1] for x in winfo)
        ib = sorted(x[2] for x in winfo)
        ia = sorted(x[3] for x in winfo)
        log_event({"event": "lora_init_a_scale", "rule": "whitened", "scale": args.lora_init_a_scale,
                   "whiten_norm": args.lora_init_a_whiten_norm,
                   "n_layers": len(winfo), "n_batches": len(wb), "mult_min": cs[0], "mult_median": cs[len(cs) // 2],
                   "mult_max": cs[-1], "iso_before_median": ib[len(ib) // 2], "iso_after_median": ia[len(ia) // 2]})
        del wb
        torch.set_rng_state(_rng_cpu)
        if _rng_cuda is not None:
            torch.cuda.set_rng_state_all(_rng_cuda)
    liger_applied = peft.liger_applied
    dense_targets = peft.dense_targets
    ucv_target_names = peft.ucv_target_names

    effective_optimizer, rank_constraint = resolve_effective_optimizer(args)

    optimizer, svd_niter = build_optimizer_from_args(
        args, bare_model, effective_optimizer, dense_targets, svd_rank)
    if args.optim_heldout_probe:
        if get_world_size() != 1:
            raise ValueError("--optim_heldout_probe currently requires one process")
        if args.optim_heldout_probe_batches < 1:
            raise ValueError("--optim_heldout_probe_batches must be at least 1")
        if not args.log_heavy_diagnostics or getattr(optimizer, "precond", None) != "factorwise":
            raise ValueError(
                "--optim_heldout_probe requires --log_heavy_diagnostics and "
                "--precond factorwise"
            )
        if (args.optim_heldout_identity_scale is not None
                and (not math.isfinite(args.optim_heldout_identity_scale)
                     or args.optim_heldout_identity_scale <= 0)):
            raise ValueError("--optim_heldout_identity_scale must be finite and positive")
    elif args.optim_heldout_probe_exit or args.optim_heldout_identity_scale is not None:
        raise ValueError(
            "--optim_heldout_probe_exit and --optim_heldout_identity_scale "
            "require --optim_heldout_probe"
        )
    if args.optim_small_slot_microbatch_probe:
        if not args.optim_heldout_probe:
            raise ValueError(
                "--optim_small_slot_microbatch_probe requires --optim_heldout_probe")
        if args.lora_r != 16:
            raise ValueError(
                "--optim_small_slot_microbatch_probe is the checkpoint-local r=16 probe")
        if args.grad_accum_steps < 2:
            raise ValueError(
                "--optim_small_slot_microbatch_probe requires grad_accum_steps >= 2 "
                "to distinguish centered and uncentered microbatch moments")
    scheduler = build_scheduler(args, optimizer)
    damped_attach(optimizer, scheduler, args, world_size=get_world_size())

    wandb_run = None
    # Wandb on rank 0 only — every rank logging the same run would either
    # corrupt the run state or require per-rank child runs that downstream
    # tooling doesn't expect.
    if args.wandb_project and is_main():
        import wandb

        run_name = args.wandb_run_name or (
            f"{args.optimizer}_lr{args.lr}_lp{args.lora_plus_multiplier}_s{args.seed}"
        )
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            resume="never",
        )

    _attempt = _current_attempt_metadata(args)
    log_event(build_config_event(
        args, attempt=_attempt, optimizer=optimizer, effective_optimizer=effective_optimizer,
        rank_constraint=rank_constraint, device=device, use_bf16=use_bf16, train_dataset=train_dataset,
        eval_dataset=eval_dataset, bare_model=bare_model, liger_applied=liger_applied,
        dense_targets=dense_targets, ucv_target_names=ucv_target_names,
        parsed_target_modules=parsed_target_modules, svd_rank=svd_rank, svd_niter=svd_niter,
        world_size=world_size, docs_per_slot_mean=docs_per_slot_mean))
    # Make this log discoverable by load_runs whatever launched it: a log outside
    # logs/<group>/run_info/logs/ is symlinked into logs/_registry/ (run_registry).
    if is_main():
        register_run_log()

    # MFU numerator: model FLOPs per step ≈ c · N_total · tokens_per_step,
    # where c is 4 for LoRA/UCV (frozen base, no param-grad pass) or 6
    # for full FT, +2 if gradient checkpointing is on. We capture N_total
    # once here so the eval-loop math is just a divide. Counts the bare
    # model (frozen base + LoRA), not the DDP/compile wrappers.
    mfu_n_params = count_total_params(bare_model)
    mfu_peak_tflops = device_peak_tflops() if device.type == "cuda" else None
    mfu_flops_per_token_per_param = flops_per_token_for_mode(
        args.training_mode, args.gradient_checkpointing,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    profiler = None
    if args.profile_steps > 0:
        from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

        os.makedirs(args.profile_dir, exist_ok=True)
        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        profiler = profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=1, active=args.profile_steps, repeat=1),
            on_trace_ready=tensorboard_trace_handler(args.profile_dir),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )
        profiler.start()

    if args.step_compile_mode is not None and not args.step_compile:
        raise ValueError("--step_compile_mode needs --step_compile")
    if getattr(args, "dimuon_stacked_state", False) and (effective_optimizer != "dimuon-lora"
                                                          or args.step_compile_mode is None):
        raise ValueError("--dimuon_stacked_state is a dimuon-lora option and needs --step_compile_mode")
    if getattr(args, "dimuon_fused_step", False) and not getattr(args, "dimuon_stacked_state", False):
        raise ValueError("--dimuon_fused_step needs --dimuon_stacked_state")
    if getattr(args, "optim_cuda_graph", False) and args.step_compile_mode is None:
        raise ValueError("--optim_cuda_graph needs --step_compile and --step_compile_mode")
    if getattr(args, "dimuon_fused_v2", False) and not getattr(args, "dimuon_fused_step", False):
        raise ValueError("--dimuon_fused_v2 needs --dimuon_fused_step")
    if args.step_compile:
        from lora_playground.step_compile import enable_step_compile
        if args.step_compile_mode is None:
            enable_step_compile(optimizer)
        else:
            mode = None if args.step_compile_mode == "default" else args.step_compile_mode
            from lora_playground.step_compile import fused_arg, is_dimuon_ref
            enable_step_compile(optimizer, mode=mode, whole_step=is_dimuon_ref(optimizer),
                                stacked=bool(getattr(args, "dimuon_stacked_state", False)),
                                fused=fused_arg(args),
                                cuda_graph=bool(getattr(args, "optim_cuda_graph", False)))
    # Schedule-Free outer loop (--schedule_free on): wraps the built (and step-compiled) optimizer; off returns it
    # unchanged. Before the resume, which restores the wrapper's z / x and sets the params to y.
    optimizer = schedule_free.from_args(args, optimizer)
    sf = optimizer if isinstance(optimizer, schedule_free.ScheduleFreeWrapper) else None
    sf_probe = None
    if sf is not None and args.sf_merged_probe_pairs > 0:
        _pairs = [(A, B) for A, B, _ in collect_lora_pairs_named(model)]
        _n = min(args.sf_merged_probe_pairs, len(_pairs))
        sf_probe = schedule_free.MergedAverageProbe(
            sf, [_pairs[round(i * (len(_pairs) - 1) / max(_n - 1, 1))] for i in range(_n)])
    if sf is not None:
        log_event({"event": "schedule_free_start", "base_optimizer": type(sf.base).__name__,
                   "n_params": sum(z.numel() for z in sf.z), "momentum_changed": sf.momentum_changed,
                   **{k: getattr(args, k) for k in schedule_free.FLAGS}})
    # Resume from checkpoint if requested. Idempotent: missing path / empty
    # dir returns None, so the same launch command works on first submission
    # and on resubmission after wall-timeout. Resume MUST happen after
    # optimizer / scheduler construction (they're the load targets) but before
    # any RNG / sampler initialization that depends on (seed, step).
    resume_state = None
    resume_segment = 0
    if args.resume_from is not None:
        resume_state = load_checkpoint(
            args.resume_from,
            bare_model=bare_model,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        if resume_state is not None and sf is not None:
            log_event({"event": "sf_resume", "step": resume_state["step"], **sf.state_summary(),
                       "beta_y": sf.beta_y, "guard_hits": sf.guard_hits})
        if resume_state is not None:
            resume_event = _resume_lineage_event(
                _attempt,
                resume_state,
                allow_checkpoint_fork=(args.freeze_factorwise_slots or args.resume_override_lr
                                       or args.resume_branch
                                       or bool(args.branch_decay_steps)),
            )
            resume_segment = resume_event["resume_segment"]
            log_event(resume_event)
            if args.resume_override_lr:
                checkpoint_lrs = override_resumed_lr(optimizer, scheduler, args.lr)
                log_event({
                    "event": "resume_lr_override",
                    "step": resume_state["step"],
                    "checkpoint_lrs": checkpoint_lrs,
                    "lr": args.lr,
                })
            if resume_restore_rng_state:
                log_event({
                    "event": "resume_debug_replay",
                    "resumed_from_step": resume_state["step"],
                    "rng_state_present": bool(
                        resume_state.get("rng_state_present", False)
                    ),
                    "replay_original_dataloader": True,
                })
            if resume_replay_original_dataloader:
                log_event({
                    "event": "resume_replay_original_dataloader",
                    "resumed_from_step": resume_state["step"],
                    "microbatches_to_skip": (
                        resume_state["step"] * resume_parent_grad_accum(args)
                    ),
                })
            else:
                # Reseed so the post-resume sampler advances to a new
                # deterministic position. Continuous in expectation, not bitwise.
                set_seed(args.seed + resume_state["step"])
    if args.resume_branch:
        if resume_state is None:
            raise ValueError(f"--resume_branch requires --resume_from to resolve to a usable checkpoint; "
                             f"none was loaded from {args.resume_from!r}.")
        log_event({
            "event": "resume_branch",
            "step": resume_state["step"],
            "parent_ckpt_path": resume_state["ckpt_path"],
            "parent_attempt_id": resume_state.get("attempt_id"),
            "parent_checkpoint_identity": resume_state.get("checkpoint_identity"),
            "data_cursor": ("parent_stream" if resume_replay_original_dataloader else "reseeded"),
            "cw_rside_switch_step": getattr(optimizer, "cw_rside_switch_step", None),
            "cw_rside_estimator": args.cw_rside_estimator,
            "cw_rside_direction": args.cw_rside_direction,
            "cw_rside_switch_kind": args.cw_rside_switch_kind,
            "cw_rside_ramp_steps": args.cw_rside_ramp_steps,
        })
    if args.freeze_factorwise_slots and resume_state is None:
        raise ValueError(
            "--freeze_factorwise_slots requires --resume_from to resolve to "
            "a usable checkpoint; no checkpoint was loaded.")
    if (args.resume_parent_grad_accum_steps and args.resume_parent_grad_accum_steps != args.grad_accum_steps
            and not resume_replay_original_dataloader):
        raise ValueError("--resume_parent_grad_accum_steps only changes the replayed-dataloader skip; "
                         "pass --resume_replay_original_dataloader with it")
    if args.branch_decay_steps:
        if resume_state is None:
            raise ValueError(
                "--branch_decay_steps requires --resume_from to resolve to a usable checkpoint; "
                f"none was loaded from {args.resume_from!r}.")
        if args.resume_override_lr:
            raise ValueError("--branch_decay_steps and --resume_override_lr are exclusive")
        scheduler, branch_event = branch_decay_scheduler(
            optimizer, scheduler, parent_step=resume_state["step"],
            decay_steps=args.branch_decay_steps, max_steps=args.max_steps)
        branch_event.update({
            "parent_ckpt_path": resume_state["ckpt_path"],
            "parent_attempt_id": resume_state.get("attempt_id"),
            "parent_checkpoint_identity": resume_state.get("checkpoint_identity"),
            "parent_lr_scheduler_type": args.lr_scheduler_type,
            "parent_grad_accum_steps": resume_parent_grad_accum(args),
            "grad_accum_steps": args.grad_accum_steps,
            "data_cursor": ("parent_stream" if resume_replay_original_dataloader else "reseeded"),
        })
        log_event(branch_event)
    start_step =(resume_state["step"] + 1) if resume_state else 1

    # Under DDP, set_epoch on the DistributedSampler ensures different shuffle
    # ordering across epochs (only matters if we ever multi-epoch; the project
    # invariant is 1-pass so this is just a forward-compat call).
    sampler_epoch = (
        0
        if resume_state is not None and resume_replay_original_dataloader
        else resume_segment
    )
    if train_sampler is not None:
        train_sampler.set_epoch(sampler_epoch)
    _fast_skip = (resume_state is not None and resume_replay_original_dataloader
                  and getattr(args, "resume_replay_fast", False))
    if _fast_skip:
        if train_sampler is not None:
            raise ValueError("--resume_replay_fast supports the single-process loader only")
        microbatches_to_skip = resume_state["step"] * resume_parent_grad_accum(args)
        train_iter = iter(skip_batches_loader(train_loader, microbatches_to_skip))
        skipped = microbatches_to_skip
    else:
        train_iter = iter(train_loader)
    heldout_probe_iter = iter(eval_loader) if args.optim_heldout_probe else None
    if resume_state is not None and resume_replay_original_dataloader:
        microbatches_to_skip = resume_state["step"] * resume_parent_grad_accum(args)
        skipped = microbatches_to_skip if _fast_skip else 0
        for _ in range(0 if _fast_skip else microbatches_to_skip):
            try:
                next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                next(train_iter)
            skipped += 1
        log_event({
            "event": "resume_replay_dataloader_aligned",
            "resumed_from_step": resume_state["step"],
            "sampler_epoch": sampler_epoch,
            "microbatches_skipped": skipped,
        })
    if resume_state is not None and resume_restore_rng_state:
        if resume_state.get("rng_state") is not None:
            rng_status = restore_rng_state(resume_state["rng_state"])
            log_event({
                "event": "resume_debug_rng_restored",
                "resumed_from_step": resume_state["step"],
                **rng_status,
            })
        else:
            log_event({
                "event": "resume_debug_rng_missing",
                "resumed_from_step": resume_state["step"],
            })
    total_tokens = resume_state["total_tokens"] if resume_state else 0
    eval_elapsed = 0.0
    # Windowed train-loss accumulator for `train_step` events.
    window_loss_sum = 0.0
    window_tokens = 0
    step_timer = None
    if args.optim_step_timing:
        from lora_playground.optim_step_timing import OptimStepTimer
        step_timer = OptimStepTimer(
            optimizer,
            profile_steps=[int(t) for t in str(args.optim_step_profile_steps).split(",") if t.strip()],
            profile_out=args.optim_step_profile_out)
    cuda_sync()
    start = time.perf_counter()
    if step_timer is not None:
        step_timer.mark_start()
    model.train()

    if start_step > args.max_steps:
        log_event({
            "event": "resume_already_complete",
            "step": resume_state["step"],
            "max_steps": args.max_steps,
        })

    # Checkpoint cadence: default to --eval_every (one save per eval). User
    # can override to e.g. 1000 to save less often than eval.
    ckpt_every = args.checkpoint_every or args.eval_every
    eval_extra = {int(t) for t in str(args.eval_extra_steps).split(",") if t.strip()}
    ckpt_extra = {int(t) for t in str(args.checkpoint_extra_steps).split(",") if t.strip()}
    keep_steps = set(keep_frac_steps(args.checkpoint_keep_fracs, args.max_steps))
    probe_patterns = [t.strip() for t in str(args.persist_probe_modules).split(",") if t.strip()]
    if keep_steps and args.checkpoint_dir is None:
        raise ValueError("--checkpoint_keep_fracs needs --checkpoint_dir")
    if probe_patterns and not keep_steps:
        raise ValueError("--persist_probe_modules needs --checkpoint_keep_fracs (windows end at kept checkpoints)")
    ckpt_extra |= keep_steps
    persist_probe = None
    if keep_steps:
        log_event({"event": "checkpoint_keep_steps", "steps": sorted(keep_steps),
                   "fracs": args.checkpoint_keep_fracs})
    if probe_patterns:
        _start = resume_state["step"] if resume_state is not None else 0
        persist_probe = StepGramProbe(collect_lora_pairs_named(model), probe_patterns, start_step=_start)
        _how = "fresh"
        if resume_state is not None:
            _how = persist_probe.restore(resume_state["ckpt_path"], _start)
        log_event({"event": "persist_probe_init", "names": [n for n, _, _ in persist_probe.pairs],
                   "window_start": persist_probe.window_start, "n_steps": persist_probe.n, "restore": _how})

    # Diagnostic snapshot driver. The optimizer carries a flag
    # `snapshot_pair_tensors` that, when True for one step, stashes pre-step
    # A, B and pre-σmax u_A, u_B into pair_state. We flip it on right before
    # the step and write the snapshot dir right after, then clear the stash.
    # Step 0 (if requested) is handled in-loop by triggering on step 1 and
    # naming the snapshot dir step_0 — pre-step A, B at step 1 IS the init
    # state, and u_A_pre at step 1 is the first Adam direction.
    snapshot_step_set: set[int] = set()
    snapshot_step0_requested = False
    if args.snapshot_steps:
        toks = [t.strip() for t in args.snapshot_steps.split(",") if t.strip()]
        snapshot_step_set = {int(t) for t in toks}
        snapshot_step0_requested = 0 in snapshot_step_set
        snapshot_step_set.discard(0)
        if args.snapshot_dir is None:
            raise ValueError(
                "--snapshot_steps requires --snapshot_dir"
            )
    optimizer_supports_snapshot = hasattr(optimizer, "snapshot_pair_tensors")
    if snapshot_step_set and not optimizer_supports_snapshot:
        log_event({
            "event": "snapshot_unsupported_optimizer",
            "optimizer": type(optimizer).__name__,
        })
        snapshot_step_set = set()
        snapshot_step0_requested = False

    # Tracked across the loop: an early-break via --abort_on_nan_eval flips
    # this so end-of-run cleanup is skipped (preserve checkpoints for
    # debugging). Natural max_steps completion AND target_eval_loss hits are
    # treated as "complete" — checkpoints get deleted by default.
    run_completed_cleanly = True

    if args.update_noise_draws > 0:
        from lora_playground import update_noise
        if resume_state is None:
            raise ValueError("--update_noise_draws requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        log_event({"event": "update_noise_start", "optimizer_class": type(optimizer).__name__,
                   "has_beta1_attr": hasattr(optimizer, "beta1"), "step": resume_state["step"]})
        res = update_noise.update_noise_probe(
            ckpt=args.resume_from, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler,
            pairs=[(A, B) for A, B, _ in _named], names=[n for _, _, n in _named],
            train_iter=train_iter, train_loader=train_loader, n_draws=args.update_noise_draws,
            accums=[int(x) for x in args.update_noise_accum.split(",")], max_grad_norm=args.max_grad_norm,
            device=device, log=log_event)
        if args.update_noise_out:
            update_noise.write(res, args.update_noise_out)
        log_event({"event": "update_noise_done"})
        return
    if args.product_line_out:
        from lora_playground import product_line
        if resume_state is None:
            raise ValueError("--product_line_out requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        res = product_line.product_line(
            ckpt=args.resume_from, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler,
            pairs=[(A, B) for A, B, _ in _named], names=[n for _, _, n in _named], train_iter=train_iter,
            train_loader=train_loader, eval_loader=eval_loader, accum_big=args.product_line_accum_big,
            accum_small=args.grad_accum_steps, max_grad_norm=args.max_grad_norm, device=device,
            n_eval=args.product_line_eval_seqs, c_grid=[float(x) for x in args.product_line_c.split(",")],
            fit_cmax=args.product_line_fit_cmax, log=log_event)
        product_line.write(res, args.product_line_out)
        log_event({"event": "product_line_done"})
        return
    if args.valley_probe_draws > 0:
        from lora_playground import valley_probe
        if resume_state is None:
            raise ValueError("--valley_probe_draws requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        res = valley_probe.valley_probe(
            ckpt=args.resume_from, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler,
            pairs=[(A, B) for A, B, _ in _named], names=[n for _, _, n in _named],
            train_iter=train_iter, train_loader=train_loader, layer=args.valley_probe_layer,
            n_draws=args.valley_probe_draws, accum=args.grad_accum_steps, max_grad_norm=args.max_grad_norm,
            device=device, n_ctx=args.valley_probe_ctx, k=args.valley_probe_k,
            lanczos_steps=args.valley_probe_lanczos, log=log_event)
        if args.valley_probe_out:
            valley_probe.write(res, args.valley_probe_out)
        log_event({"event": "valley_probe_done"})
        return
    if args.branch_curv_draws > 0 and args.branch_scalar_p_out:
        from lora_playground import branch_curvature
        if resume_state is None:
            raise ValueError("--branch_scalar_p_out requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        res = branch_curvature.branch_draw_gram(
            ckpt=args.resume_from, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler,
            pairs=[(A, B) for A, B, _ in _named], names=[n for _, _, n in _named], train_iter=train_iter,
            train_loader=train_loader, n_draws=args.branch_curv_draws, accum=args.grad_accum_steps,
            max_grad_norm=args.max_grad_norm, device=device, log=log_event, n_ctx=args.branch_curv_ctx,
            scale=args.lora_alpha / args.lora_r, pair_cross_draws=args.branch_scalar_pair_cross,
            tokens=args.branch_scalar_tokens, gn_gram_draws=args.branch_scalar_gn_gram)
        branch_curvature.write(res, args.branch_scalar_p_out)
        log_event({"event": "branch_draw_gram_done"})
        return
    if args.branch_curv_draws > 0 and args.branch_scalar_out:
        from lora_playground import branch_curvature
        if resume_state is None:
            raise ValueError("--branch_scalar_out requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        _names = [n for _, _, n in _named]
        res = branch_curvature.branch_scalar(
            ckpt=args.resume_from, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler,
            pairs=[(A, B) for A, B, _ in _named], names=_names, train_iter=train_iter, train_loader=train_loader,
            eval_loader=eval_loader, n_pilot=args.branch_curv_draws, n_batches=args.branch_scalar_batches,
            n_sign=args.branch_scalar_sign, accum=args.grad_accum_steps, max_grad_norm=args.max_grad_norm,
            device=device, n_ctx=args.branch_curv_ctx, n_line_ctx=args.branch_scalar_line_ctx,
            line_pairs=branch_curvature.pick_line_pairs(_names, args.branch_scalar_line_pairs),
            scale=args.lora_alpha / args.lora_r, log=log_event)
        branch_curvature.write(res, args.branch_scalar_out)
        print(branch_curvature.format_summary(res), file=sys.stderr, flush=True)
        log_event({"event": "branch_scalar_done"})
        return
    if args.branch_curv_draws > 0 and args.branch_curv_est_out:
        from lora_playground import branch_curv_est
        if resume_state is None:
            raise ValueError("--branch_curv_est_out requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        res = branch_curv_est.branch_curv_estimators(
            ckpt=args.resume_from, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler,
            pairs=[(A, B) for A, B, _ in _named], names=[n for _, _, n in _named],
            train_iter=train_iter, train_loader=train_loader, n_draws=args.branch_curv_draws,
            accum=args.grad_accum_steps, max_grad_norm=args.max_grad_norm, device=device,
            n_ctx=args.branch_curv_ctx, n_seq=args.branch_curv_est_seq, n_micro=args.branch_curv_est_micro,
            curv_beta=getattr(optimizer, "curv_beta", 0.99), n_exact_check=args.branch_curv_est_check,
            seed=args.seed, log=log_event, parts=args.branch_curv_est_parts.split(","))
        branch_curv_est.write(res, args.branch_curv_est_out)
        log_event({"event": "branch_curv_est_done"})
        return
    if args.branch_curv_draws > 0:
        from lora_playground import branch_curvature
        if resume_state is None:
            raise ValueError("--branch_curv_draws requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        res = branch_curvature.branch_curvature(
            ckpt=args.resume_from, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler,
            pairs=[(A, B) for A, B, _ in _named], names=[n for _, _, n in _named],
            train_iter=train_iter, train_loader=train_loader, n_draws=args.branch_curv_draws,
            accum=args.grad_accum_steps, max_grad_norm=args.max_grad_norm, device=device,
            n_ctx=args.branch_curv_ctx, pair_noise_draws=args.branch_curv_pair_noise, log=log_event)
        if args.branch_curv_out:
            branch_curvature.write(res, args.branch_curv_out)
        log_event({"event": "branch_curv_done"})
        return
    if args.assumption_ema_mode is not None:
        from lora_playground import assumption_ema
        if resume_state is None:
            raise ValueError("--assumption_ema_mode requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        _ctx = assumption_ema._Ctx(args.resume_from, bare_model, model, optimizer, scheduler,
                                   [(A, B) for A, B, _ in _named], [n for _, _, n in _named], train_loader,
                                   args.assumption_probe_accum, args.max_grad_norm, device,
                                   args.assumption_probe_ema_adapter)
        log_event({"event": "assumption_ema_start", "mode": args.assumption_ema_mode, "step": resume_state["step"]})
        if args.assumption_ema_mode == "accum":
            assumption_ema.accumulate(_ctx, out_dir=args.assumption_ema_dir,
                                      groups=[int(g) for g in args.assumption_ema_groups.split(",")],
                                      group_size=args.assumption_ema_group_size,
                                      seed_base=args.assumption_ema_seed_base,
                                      split=(args.assumption_ema_split if args.assumption_ema_split is not None
                                             else (1 if args.assumption_probe_ema_adapter else 4)),
                                      log=log_event)
        elif args.assumption_ema_mode == "check":
            assumption_ema.kernel_check(_ctx, train_model=model, seed=args.assumption_ema_seed_base, log=log_event)
        else:
            if args.assumption_ema_mode == "t2":
                res = assumption_ema.t2(_ctx, out_dir=args.assumption_ema_dir, n_t2=args.assumption_ema_t2,
                                        horizon=args.assumption_probe_horizon, log=log_event)
            elif args.assumption_ema_mode == "synbuf":
                res = assumption_ema.synbuf(_ctx, out_dir=args.assumption_ema_dir,
                                            n_draws=args.assumption_ema_synbuf_draws, n_t2=args.assumption_ema_t2,
                                            beta1=args.beta1, horizon=args.assumption_probe_horizon, log=log_event)
            else:
                res = assumption_ema.analyse_only(_ctx, out_dir=args.assumption_ema_dir,
                                                  horizon=args.assumption_probe_horizon, log=log_event)
            res["summary"]["step"] = resume_state["step"]
            with open(args.assumption_ema_out, "w") as f:
                json.dump(res, f)
        log_event({"event": "assumption_ema_done"})
        return
    if args.assumption_probe_draws > 0:
        from lora_playground import assumption_probe
        if resume_state is None:
            raise ValueError("--assumption_probe_draws requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        log_event({"event": "assumption_probe_start", "step": resume_state["step"],
                   "ema_adapter": args.assumption_probe_ema_adapter})
        res = assumption_probe.assumption_probe(
            ckpt=args.resume_from, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler,
            pairs=[(A, B) for A, B, _ in _named], names=[n for _, _, n in _named],
            train_iter=train_iter, train_loader=train_loader, n_draws=args.assumption_probe_draws,
            grad_accum=args.assumption_probe_accum, max_grad_norm=args.max_grad_norm, device=device, log=log_event,
            ema_adapter=args.assumption_probe_ema_adapter, n_t2=args.assumption_probe_t2,
            n_half=args.assumption_probe_half, horizon=args.assumption_probe_horizon)
        if args.assumption_probe_out:
            assumption_probe.write(res, args.assumption_probe_out)
        log_event({"event": "assumption_probe_done"})
        return
    if args.support_grad_microbatches > 0:
        from lora_playground import support_grad
        if resume_state is None:
            raise ValueError("--support_grad_microbatches requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        log_event({"event": "support_grad_start", "step": resume_state["step"]})
        rec = support_grad.support_grad_probe(
            model=model, pairs=[(A, B) for A, B, _ in _named], names=[n for _, _, n in _named],
            train_iter=train_iter, train_loader=train_loader, n_micro=args.support_grad_microbatches,
            device=device, log=log_event)
        if args.support_grad_out:
            support_grad.write(rec, args.support_grad_out)
        log_event({"event": "support_grad_done"})
        return
    if args.activation_step_batches > 0:
        from lora_playground import activation_step
        if resume_state is None:
            raise ValueError("--activation_step_batches requires --resume_from to resolve to a checkpoint")
        _named = collect_lora_pairs_named(model)
        log_event({"event": "activation_step_start", "step": resume_state["step"]})
        rec = activation_step.activation_step_probe(
            ckpt=args.resume_from, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler,
            pairs=[(A, B) for A, B, _ in _named], names=[n for _, _, n in _named],
            train_iter=train_iter, train_loader=train_loader, eval_loader=eval_loader,
            n_batches=args.activation_step_batches, grad_accum=args.grad_accum_steps,
            max_grad_norm=args.max_grad_norm, device=device, log=log_event)
        if args.activation_step_out:
            activation_step.write(rec, args.activation_step_out)
        log_event({"event": "activation_step_done"})
        return
    weight_ema = None
    if args.weight_ema_betas:
        from lora_playground.weight_ema import WeightEMA
        weight_ema = WeightEMA(model.parameters(), [float(x) for x in args.weight_ema_betas.split(",")])
        log_event({"event": "weight_ema_start", "step": start_step, "betas": weight_ema.betas,
                   "n_params": sum(p.numel() for p in weight_ema.params)})
    bema = None
    if args.bema:
        from lora_playground.bema import BEMA
        bema = BEMA(model.parameters(), kappa=args.bema_kappa, eta=args.bema_eta, gamma=args.bema_gamma,
                    rho=args.bema_rho, burnin=args.bema_burnin, every=args.bema_every)
        log_event({"event": "bema_start", "step": start_step, "kappa": bema.kappa, "eta": bema.eta,
                   "gamma": bema.gamma, "rho": bema.rho, "burnin": bema.burnin, "every": bema.every,
                   "n_params": sum(p.numel() for p in bema.params)})
    adapter_steps = set()
    if args.save_adapter_steps:
        if not args.save_adapter_dir:
            raise ValueError("--save_adapter_steps needs --save_adapter_dir")
        adapter_steps = {int(x) for x in args.save_adapter_steps.split(",") if x.strip()}
    grad_proj = None
    if args.grad_proj_dump:
        if not args.grad_proj_basis:
            raise ValueError("--grad_proj_dump needs --grad_proj_basis")
        if is_main():
            from lora_playground.grad_proj import GradProjDumper
            grad_proj = GradProjDumper(collect_lora_pairs_named(model), args.grad_proj_basis, args.grad_proj_dump,
                                       every=args.grad_proj_every, flush_every=args.grad_proj_flush_every)
            log_event({"event": "grad_proj_start", "step": start_step, "out": args.grad_proj_dump,
                       "basis": args.grad_proj_basis, "sides": grad_proj.meta_sides})
    merged_pairs = None
    gauge_rec = gauge_pairs = None
    if args.gauge_log_out:
        from lora_playground.gauge_transport import TrainGaugeRecorder
        _gnamed = collect_lora_pairs_named(model)
        gauge_pairs = [(A, B) for A, B, _ in _gnamed]
        gauge_names = [n for _, _, n in _gnamed]
        gauge_rec = TrainGaugeRecorder(len(gauge_pairs), args.lora_r, device)
        gauge_rec.autosave(args.gauge_log_out, gauge_names, every=100)
        log_event({"event": "gauge_log_start", "n_pairs": len(gauge_pairs), "out": args.gauge_log_out})
    loss_probe_batches = None
    loss_probe_factors = None
    freeze_A_params = None
    sharp_ctx = None
    bal_probe = None
    if args.sharpness_every > 0:
        from lora_playground import precond_sharpness
        if world_size > 1:
            raise ValueError("--sharpness_every is single-process only")
        precond_sharpness.optimizer_kind(optimizer)          # fail fast on an unsupported optimizer
    dsharp_params = None
    if args.lowrank_track_dsharp < 0:
        raise ValueError("--lowrank_track_dsharp must be >= 0")
    if args.lowrank_track_dsharp > 0:
        if torch.distributed.is_available() and torch.distributed.is_initialized() \
                and torch.distributed.get_world_size() > 1:
            raise ValueError("--lowrank_track_dsharp is single-process only (its extra backward bypasses DDP)")
        from lora_playground import dsharp as _dsharp
        dsharp_params = [p for p in bare_model.parameters() if p.requires_grad]
    for step in range(start_step, args.max_steps + 1):
        dsharp_theta0 = None
        if dsharp_params is not None and step % args.lowrank_track_dsharp == 0:
            dsharp_theta0 = [p.detach().clone() for p in dsharp_params]     # theta_t, before the step
        # Diagnostic snapshot: flip the optimizer's stash flag before the step
        # so it captures A_pre, B_pre, u_A_pre, u_B_pre into pair_state for
        # the in-flight step. snapshot_label names the output subdir:
        #   - step ∈ snapshot_step_set → label = step
        #   - step == 1 and step-0 was requested → label = 0 (init state +
        #     first Adam direction)
        snapshot_label = None
        if optimizer_supports_snapshot:
            if step in snapshot_step_set:
                optimizer.snapshot_pair_tensors = True
                snapshot_label = step
            elif step == 1 and snapshot_step0_requested:
                optimizer.snapshot_pair_tensors = True
                snapshot_label = 0

        pre_step_callback = None
        heldout_batch = None
        if args.optim_heldout_probe and step % args.optim_diagnostics_every == 0:
            heldout_batch = []
            for _ in range(args.optim_heldout_probe_batches):
                try:
                    heldout_batch.append(next(heldout_probe_iter))
                except StopIteration:
                    heldout_probe_iter = iter(eval_loader)
                    heldout_batch.append(next(heldout_probe_iter))

            def pre_step_callback(batch=heldout_batch):
                attach_heldout_factor_grads(model, optimizer, batch, device)

        sharp_cap = None
        if args.sharpness_every > 0 and step % args.sharpness_every == 0:
            sharp_holder = {}
            _prev_cb = pre_step_callback

            def pre_step_callback(_prev=_prev_cb, _h=sharp_holder):
                if _prev is not None:
                    _prev()
                _h["cap"] = precond_sharpness.capture(optimizer)
            sharp_cap = sharp_holder

        bal_due = None
        if args.balance_diagnostics_every > 0 and step % args.balance_diagnostics_every == 0:
            if bal_probe is None:
                from lora_playground.balance_probe import TrainerBalanceProbe
                bal_probe = TrainerBalanceProbe(bare_model, args.lora_alpha / args.lora_r)
            bal_due = bal_probe
            bal_lr = scheduler.get_last_lr()[0]
            _prev_bal = pre_step_callback

            def pre_step_callback(_prev=_prev_bal, _b=bal_due):
                if _prev is not None:
                    _prev()
                _b.pre(optimizer)

        merged_pre = None
        if args.merged_step_every > 0 and step % args.merged_step_every == 0:
            if merged_pairs is None:
                _named = collect_lora_pairs_named(model)
                merged_pairs = [(A, B) for A, B, _ in _named]
                merged_names = [n for _, _, n in _named]
            merged_pre = snapshot_lora_factors(merged_pairs)
            merged_lr = scheduler.get_last_lr()[0]
        loss_probe_pre = None
        if merged_pre is not None and args.loss_delta_probe_batches > 0:
            if loss_probe_batches is None:
                probe_it = iter(eval_loader)
                loss_probe_batches = [batch_to_device(next(probe_it), device)
                                      for _ in range(args.loss_delta_probe_batches)]
                del probe_it
            loss_probe_pre = per_example_losses(bare_model, loss_probe_batches, args.loss_delta_probe_fp32)
            # Repeat on identical weights: the measurement's own noise floor.
            loss_probe_repeat = per_example_losses(bare_model, loss_probe_batches, args.loss_delta_probe_fp32) - loss_probe_pre
            loss_probe_factors = merged_pre
        if args.freeze_lora_A:
            if freeze_A_params is None:
                freeze_A_params = [A for A, _, _ in collect_lora_pairs_named(model)]
                log_event({"event": "freeze_lora_A", "n_pairs": len(freeze_A_params)})
            freeze_A_snap = [A.detach().clone() for A in freeze_A_params]
        if gauge_rec is not None:
            gauge_rec.pre(gauge_pairs)
        if persist_probe is not None:
            persist_probe.pre()
        step_loss, step_tokens, train_iter, norm_stats = run_one_train_step(
            model, optimizer, train_iter, train_loader,
            grad_accum_steps=args.grad_accum_steps,
            max_grad_norm=args.max_grad_norm,
            device=device,
            pre_step_callback=pre_step_callback,
            capture_factor_microbatch_grads=(
                args.optim_small_slot_microbatch_probe
                and heldout_batch is not None
            ),
            step_fn=None if step_timer is None else step_timer.step_fn(step),
            grad_probe=(None if grad_proj is None or not grad_proj.due(step)
                        else functools.partial(grad_proj.record, step)),
        )
        if persist_probe is not None:
            persist_probe.post()
        if getattr(optimizer, "_dmp_on", False):      # --damped_placement: θ̃ per side at each refresh sync
            for rec in optimizer.damped_pop_log():
                optimizer._dmp_nlog = getattr(optimizer, "_dmp_nlog", 0) + 1
                if (optimizer._dmp_nlog - 1) % max(1, int(args.damped_log_every)) == 0:
                    log_event(damped_theta_event(rec))
        if args.freeze_lora_A:
            with torch.no_grad():
                for A, A0 in zip(freeze_A_params, freeze_A_snap):
                    A.copy_(A0)
            freeze_A_snap = None
        if gauge_rec is not None:
            gauge_rec.post(gauge_pairs, step)
        if bal_due is not None:
            log_event({"event": "balance", "step": step, **bal_due.post(optimizer, bal_lr)})
        if sharp_cap is not None and "cap" in sharp_cap:
            cap = sharp_cap.pop("cap")
            _core = getattr(bare_model, "_orig_mod", bare_model)
            if sharp_ctx is None:
                # iter(DataLoader) draws its base seed from the global RNG: fork it so training is unchanged.
                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    _it = iter(eval_loader)
                    _bs = []
                    while sum(b["input_ids"].shape[0] for b in _bs) < args.sharpness_ctx:
                        try:
                            _bs.append(next(_it))
                        except StopIteration:
                            break
                    del _it
                sharp_ctx = precond_sharpness.split_contexts(_bs, args.sharpness_ctx, device)
            # theta1 (as applied, native dtype); the measurement runs at theta0 and theta1 is restored exactly.
            with torch.no_grad():
                theta1 = [p.detach().clone() for p in cap["params"]]
                deltas = [p1.float() - p0 for p1, p0 in zip(theta1, cap["theta0"])]
                for p, p0 in zip(cap["params"], cap["theta0"]):
                    p.copy_(p0.to(p.dtype))
            probe = None
            try:
                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    probe = precond_sharpness.HeldoutProbe(_core, cap["params"], *sharp_ctx)
                    res = precond_sharpness.measure(
                        optimizer, cap, deltas, probe, damping=args.sharpness_damping,
                        lanczos_iters=args.sharpness_lanczos, topk=args.sharpness_topk,
                        jvp_factors=args.sharpness_jvp_factors, seed=step)
                log_event({"event": "precond_sharpness", "step": step, "lr": scheduler.get_last_lr()[0], **res})
            finally:
                if probe is not None:
                    probe.restore()
                with torch.no_grad():
                    for p, p1 in zip(cap["params"], theta1):
                        p.copy_(p1)
                del cap, theta1, deltas, probe
        if heldout_batch is not None:
            heldout_direction_losses = measure_heldout_factor_directions(
                model, optimizer, heldout_batch, device,
                identity_scale=args.optim_heldout_identity_scale,
            )
            log_event({
                "event": "cw_shadow_heldout_loss",
                "step": step,
                **heldout_direction_losses,
            })
            if args.optim_heldout_probe_exit:
                log_event({"event": "optim_heldout_probe_exit", "step": step})
                break
        if merged_pre is not None:
            norms = merged_step_norms(merged_pairs, merged_pre)
            merged_pre_for_spectrum = merged_pre
            merged_pre = None
            if norms:
                ptl = [n / max(merged_lr, 1e-30) for n in norms]
                srt = sorted(ptl)
                log_event({
                    "event": "merged_step",
                    "step": step,
                    "lr": merged_lr,
                    "lora_scaling": args.lora_alpha / args.lora_r,
                    "merged_tangent_over_lr": ptl,
                    "merged_tangent_over_lr_median": srt[len(srt) // 2] if len(srt) % 2 else 0.5 * (srt[len(srt) // 2 - 1] + srt[len(srt) // 2]),
                    "merged_tangent_over_lr_mean": sum(ptl) / len(ptl),
                    "merged_tangent_rss": math.sqrt(sum(n * n for n in norms)),
                    # ||B A||_F per pair after this step (raw factors): final-adapter displacement, the
                    # alternative to S-bar as the rank-transfer quantity
                    # (||dB A0||^2, ||B0 dA||^2) per pair: which factor's step carries the merged step
                    "step_parts_sq": (sp := merged_step_parts(merged_pairs, merged_pre_for_spectrum)),
                    "dBA_share_median": sorted(x[0] / max(x[0] + x[1], 1e-30) for x in sp)[len(sp) // 2] if sp else None,
                    "adapter_norm": (an := adapter_norms(merged_pairs)),
                    "adapter_norm_median": sorted(an)[len(an) // 2] if len(an) % 2 else 0.5 * (sorted(an)[len(an) // 2 - 1] + sorted(an)[len(an) // 2]),
                    # cw_merged_fro: cumulative per-pair count of steps where the cancellation floor bound
                    # (optim.merged_fro_step), summed over pairs, and the pair-steps it was taken over
                    **({"merged_fro_floor_hits": getattr(optimizer, "merged_fro_floor_hits").sum().item(),
                        "merged_fro_pair_steps": getattr(optimizer, "merged_fro_steps").sum().item(),
                        "merged_fro_floor_hit_pairs": int((getattr(optimizer, "merged_fro_floor_hits") > 0).sum().item())}
                       if getattr(optimizer, "merged_fro_floor_hits", None) is not None else {}),
                })
            if args.factor_geom_log:
                geo = factor_update_geometry(merged_pairs, merged_pre_for_spectrum)

                def _med(key):
                    v = sorted(x[key] for x in geo if x[key] == x[key])
                    return None if not v else (v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2]))
                log_event({
                    "event": "factor_geom",
                    "step": step,
                    "lr": merged_lr,
                    **{k + "_median": _med(k) for k in ("stable_rank_A", "stable_rank_B", "balance_resid",
                                                        "weak_share_A", "weak_share_B")},
                    "merged_tangent_median": (sorted(norms)[len(norms) // 2] if len(norms) % 2 else
                                              0.5 * (sorted(norms)[len(norms) // 2 - 1] + sorted(norms)[len(norms) // 2]))
                                             if norms else None,
                    "per_pair": {k: [x[k] for x in geo] for k in geo[0]} if geo else {},
                })
            if args.merged_step_spectrum:
                # chi = ||U||_2 / lr (fraction of the spectral budget used; PoLoRA bounds it by 1),
                # srank(U) = ||U||_F^2 / ||U||_2^2, factor spectral norms, and the full spectrum of
                # the middle decoder layer's pairs every 10th logging step.
                spectra = merged_step_spectra(merged_pairs, merged_pre_for_spectrum)
                lr_ = max(merged_lr, 1e-30)
                ev = {
                    "event": "merged_spectrum",
                    "step": step,
                    "lr": merged_lr,
                    "smax_over_lr": [sv[0].item() / lr_ for sv in spectra],
                    "srank": [(sv.square().sum() / sv[0].square().clamp_min(1e-60)).item() for sv in spectra],
                    "A_smax": [sigma_max_power_iter(A0.float())[0].item() for A0, _ in merged_pre_for_spectrum],
                    "B_smax": [sigma_max_power_iter(B0.float())[0].item() for _, B0 in merged_pre_for_spectrum],
                    # float64 on CPU: the float32 CUDA eigvalsh fails to converge on near-degenerate Grams at r256
                    # (and raises asynchronously, past any guard), which killed whole runs from a diagnostic.
                    "A_smin": [_smin_gram(A0.float() @ A0.float().T) for A0, _ in merged_pre_for_spectrum],
                    "B_smin": [_smin_gram(B0.float().T @ B0.float()) for _, B0 in merged_pre_for_spectrum],
                    "A_fro": [A0.float().norm().item() for A0, _ in merged_pre_for_spectrum],
                    "B_fro": [B0.float().norm().item() for _, B0 in merged_pre_for_spectrum],
                }
                if step % (10 * args.merged_step_every) == 0 or step == args.merged_step_every:
                    _depths = sorted({int(n.split("layers.")[1].split(".")[0]) for n in merged_names if "layers." in n})
                    mid = f"layers.{_depths[len(_depths) // 2]}." if _depths else "\0"
                    ev["spectrum_over_lr"] = {n: (sv / lr_).tolist() for n, sv in zip(merged_names, spectra) if mid in n}
                log_event(ev)
            merged_pre_for_spectrum = None
        if loss_probe_pre is not None:
            # Along the factor path (A0 + t dA, B0 + t dB), per-example loss f_i(t) = a_i t + b_i t² + O(t³).
            # Evaluating t = 1 (post-step) and t = 1/2 gives a_i = 4 f_i(1/2) - f_i(1) (first-order
            # progress) and b_i = 2 (f_i(1) - 2 f_i(1/2)) (second-order cost). Params are restored exactly.
            dl = per_example_losses(bare_model, loss_probe_batches, args.loss_delta_probe_fp32) - loss_probe_pre
            post = snapshot_lora_factors(merged_pairs)
            with torch.no_grad():
                for (A, B), (A0, B0), (A1, B1) in zip(merged_pairs, loss_probe_factors, post):
                    A.copy_(0.5 * (A0.float() + A1.float()))
                    B.copy_(0.5 * (B0.float() + B1.float()))
            dh = per_example_losses(bare_model, loss_probe_batches, args.loss_delta_probe_fp32) - loss_probe_pre
            with torch.no_grad():
                for (A, B), (A1, B1) in zip(merged_pairs, post):
                    A.copy_(A1)
                    B.copy_(B1)
            # Noise-floor control: same eval at A0 + 1e-3 dA, B0 + 1e-3 dB. Its true loss change is ~1e-3 of
            # the step's first-order term, so floor_rms measures the forward's rounding noise under a nonzero
            # weight change (repeat_rms only covers an identical-weight rerun, which is bit-exact).
            with torch.no_grad():
                for (A, B), (A0, B0), (A1, B1) in zip(merged_pairs, loss_probe_factors, post):
                    A.copy_(A0.float() + 1e-3 * (A1.float() - A0.float()))
                    B.copy_(B0.float() + 1e-3 * (B1.float() - B0.float()))
            dfloor = per_example_losses(bare_model, loss_probe_batches, args.loss_delta_probe_fp32) - loss_probe_pre
            with torch.no_grad():
                for (A, B), (A1, B1) in zip(merged_pairs, post):
                    A.copy_(A1)
                    B.copy_(B1)
            lin, quad = 4.0 * dh - dl, 2.0 * (dl - 2.0 * dh)
            log_event({
                "event": "loss_delta",
                "step": step,
                "lr": merged_lr,
                "n_examples": int(dl.numel()),
                "loss_before_mean": loss_probe_pre.mean().item(),
                "delta_rms": dl.square().mean().sqrt().item(),
                "repeat_rms": loss_probe_repeat.square().mean().sqrt().item(),
                "floor_rms": dfloor.square().mean().sqrt().item(),
                "floor_mean": dfloor.mean().item(),
                "probe_fp32": bool(args.loss_delta_probe_fp32),
                "delta_mean": dl.mean().item(),
                "delta_abs_mean": dl.abs().mean().item(),
                "delta_half_mean": dh.mean().item(),
                "first_order_rms": lin.square().mean().sqrt().item(),
                "first_order_mean": lin.mean().item(),
                "second_order_mean": quad.mean().item(),
            })
            loss_probe_pre = loss_probe_factors = post = None
        if dsharp_theta0 is not None:
            # theta_{t+1} as applied; measured on the next step's microbatches, which the iterator then serves again
            train_iter, _dsb = _dsharp.peek_batches(train_iter, args.grad_accum_steps)
            _dsr = None if _dsb is None else _dsharp.directional_sharpness(
                model, dsharp_params, dsharp_theta0, _dsb, args.grad_accum_steps, device)
            log_event({"event": "dsharp", "step": step, **(_dsr if _dsr is not None else {"skipped": True})})
            dsharp_theta0 = _dsb = _dsr = None
        scheduler.step()
        if sf_probe is not None:
            sf_probe.update()
        if sf is not None:
            for _ev in sf.drain_events():
                log_event({"event": "sf_step", **_ev})
        if weight_ema is not None:
            weight_ema.update()
        if bema is not None:
            bema.update(step)
        _rb =getattr(optimizer, "_last_rebalance", None)
        if _rb is not None and _rb.get("step") == step:
            log_event({"event": "rebalance", **_rb})
        _ss = getattr(optimizer, "_last_step_schedule", None)
        if _ss is not None and _ss.get("step") == step and step % 100 == 0:
            log_event({"event": "step_schedule", **_ss})
        total_tokens += step_tokens
        window_loss_sum += step_loss
        window_tokens += step_tokens
        if profiler is not None:
            profiler.step()

        # Per-window train-loss event (cheap; no held-out eval). Emitted on
        # every multiple of train_loss_every — including eval steps, so the
        # window length is consistent (last train_loss_every steps) and
        # doesn't grow when an eval step falls within the window.
        if args.train_loss_every > 0 and step % args.train_loss_every == 0:
            log_event({
                "event": "train_step",
                "step": step,
                "train_loss": window_loss_sum / max(window_tokens, 1),
                "tokens": total_tokens,
                "lr": scheduler.get_last_lr()[0],
            })
            if norm_stats:
                log_event({
                    "event": "train_norms",
                    "step": step,
                    **norm_stats,
                })
            if wandb_run is not None:
                wandb_run.log(
                    {"train_loss": window_loss_sum / max(window_tokens, 1)},
                    step=step,
                )
            window_loss_sum = 0.0
            window_tokens = 0

        if step % args.eval_every == 0 or step == args.max_steps or step in eval_extra:
            cuda_sync()
            train_elapsed = time.perf_counter() - start - eval_elapsed
            eval_start = time.perf_counter()
            if sf is None:
                eval_loss = evaluate(model, eval_loader, device)
            else:
                # eval_loss is the shipped point x; the query point y is logged beside it (sf_eval).
                with sf.at_x():
                    eval_loss = evaluate(model, eval_loader, device)
                sf_eval_y = (evaluate_rng_neutral(model, eval_loader, device)
                             if args.sf_eval_y == "on" else None)
            cuda_sync()
            eval_sec = time.perf_counter() - eval_start
            eval_elapsed += eval_sec
            eval_payload = make_eval_payload(
                step=step, start_step=start_step, step_loss=step_loss, step_tokens=step_tokens,
                eval_loss=eval_loss, total_tokens=total_tokens,
                start_tokens=resume_state["total_tokens"] if resume_state else 0,
                train_elapsed=train_elapsed, eval_sec=eval_sec, resume_segment=resume_segment,
                lr=scheduler.get_last_lr()[0], device=device, mfu_n_params=mfu_n_params,
                mfu_peak_tflops=mfu_peak_tflops, mfu_flops_per_token_per_param=mfu_flops_per_token_per_param)
            log_event(eval_payload)
            if sf is not None:
                log_event({"event": "sf_eval", "step": step, "eval_loss_x": eval_loss, "eval_loss_y": sf_eval_y,
                           **{k: v for k, v in sf.last.items() if k != "step"},
                           **(sf_probe.gaps() if sf_probe is not None else {})})
            if weight_ema is not None and weight_ema.n > 0:
                for _b, _l in weight_ema.evaluate(lambda: evaluate_rng_neutral(model, eval_loader, device)).items():
                    log_event({"event": "ema_eval", "averager": "ema", "step": step, "beta": _b,
                               "n_avg": weight_ema.n, "eval_loss_ema": _l, "eval_loss": eval_loss,
                               "floor_ema": eval_loss - _l})
            if bema is not None and bema.n > 0:
                _l = bema.evaluate(lambda: evaluate_rng_neutral(model, eval_loader, device))
                log_event({"event": "ema_eval", "averager": "bema", "step": step, "beta": None,
                           "n_avg": bema.n, "bema_last_step": bema.last_t, "bema_alpha": bema.last_alpha,
                           "bema_beta": bema.last_beta, "bema_kappa": bema.kappa, "bema_eta": bema.eta,
                           "eval_loss_ema": _l, "eval_loss": eval_loss, "floor_ema": eval_loss - _l})
            if wandb_run is not None:
                wandb_run.log(
                    {k: v for k, v in eval_payload.items() if k not in ("event",)},
                    step=step,
                )
            if args.abort_on_nan_eval and not math.isfinite(eval_loss):
                log_event({
                    "event": "abort_on_nan_eval",
                    "step": step,
                    "eval_loss": eval_loss,
                })
                run_completed_cleanly = False
                break
            if (
                args.abort_on_eval_loss_above is not None
                and math.isfinite(eval_loss)
                and eval_loss > args.abort_on_eval_loss_above
            ):
                log_event({
                    "event": "abort_on_eval_loss_above",
                    "step": step,
                    "eval_loss": eval_loss,
                    "threshold": args.abort_on_eval_loss_above,
                })
                run_completed_cleanly = False
                break
            if args.target_eval_loss is not None and eval_loss <= args.target_eval_loss:
                break

        # Diagnostic snapshot save. Fires AFTER the step (and after eval) so
        # the optimizer's pair_state holds the freshly-stashed A, B (§9
        # factor inputs) and u_A, u_B (Adam-RMS direction, pre-σmax). Save dir is <snapshot_dir>/step_{label} where
        # label = 0 for the special-case step-0 request, else the step index.
        # Independent of --checkpoint_keep_last pruning.
        if (
            snapshot_label is not None
            and args.snapshot_dir is not None
            and is_main()
        ):
            snap_path = Path(args.snapshot_dir) / f"step_{snapshot_label}"
            try:
                save_checkpoint(
                    snap_path,
                    bare_model=bare_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    total_tokens=total_tokens,
                    resume_segment=resume_segment,
                    cfg_snapshot={"command": " ".join(
                        shlex.quote(a) for a in sys.argv
                    )},
                    attempt_id=_attempt["attempt_id"],
                    checkpoint_identity=_attempt["checkpoint_identity"],
                )
                log_event({
                    "event": "snapshot_saved",
                    "step": step,
                    "label": snapshot_label,
                    "path": str(snap_path),
                })
            except Exception as e:
                log_event({
                    "event": "snapshot_save_failed",
                    "step": step,
                    "label": snapshot_label,
                    "error": f"{type(e).__name__}: {e}",
                })
            finally:
                for ps in optimizer.pair_state.values():
                    for k in ("A", "B", "u_A", "u_B"):
                        ps.pop(k, None)
                optimizer.snapshot_pair_tensors = False

        # ml_utils.multiqueue migration (`mu-multiqueue make --migrate`): a faster
        # route asked this run to hand over (MQ_YIELD_FILE exists). Checked every
        # MQ_YIELD_CHECK_EVERY steps, OR-reduced across ranks so all stop together;
        # the step then saves a checkpoint, writes the handoff and exits MQ_YIELD_EXIT.
        # Inert unless MQ_YIELD_FILE is set (only multiqueue migrate launchers set it).
        yield_now = False
        if (args.checkpoint_dir is not None and step < args.max_steps
                and step % MQ_YIELD_CHECK_EVERY == 0):
            want = 1.0 if _mq_yield_requested() else 0.0
            if get_world_size() > 1:
                want = all_reduce_mean(torch.tensor(want, device=device, dtype=torch.float64),
                                       torch.tensor(1.0, device=device, dtype=torch.float64))
            yield_now = want > 0

        if step in adapter_steps and is_main():
            from safetensors.torch import save_file
            _t = {}
            with (sf.at_x() if sf is not None else contextlib.nullcontext()):   # SF ships x
                for A, B, name in collect_lora_pairs_named(model):
                    _t[f"{name}.A"] = A.detach().float().cpu().contiguous()
                    _t[f"{name}.B"] = B.detach().float().cpu().contiguous()
            os.makedirs(args.save_adapter_dir, exist_ok=True)
            _path = os.path.join(args.save_adapter_dir, f"adapter_step{step}.safetensors")
            save_file(_t, _path, metadata={"step": str(step), "lora_r": str(args.lora_r)})
            log_event({"event": "adapter_saved", "path": _path, "step": step, "n_pairs": len(_t) // 2})

        # Checkpoint save. Cadence is `--checkpoint_every` if set, else
        # `--eval_every` so the default matches the eval+save coupling.
        # The final step always saves regardless. Save AFTER the eval block
        # so target_eval_loss / NaN-abort breaks bypass the save; that
        # preserves the "abort retains checkpoints" semantic of `--keep_*`.
        if (
            args.checkpoint_dir is not None
            and is_main()
            and (step % ckpt_every == 0 or step == args.max_steps or yield_now
                 or step in ckpt_extra)
        ):
            if grad_proj is not None:
                grad_proj.flush()          # the dump never lags the resume point
            try:
                save_checkpoint(
                    ckpt_dir_for_step(args.checkpoint_dir, step),
                    bare_model=bare_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    total_tokens=total_tokens,
                    resume_segment=resume_segment,
                    cfg_snapshot={"command": " ".join(
                        shlex.quote(a) for a in sys.argv
                    )},
                    attempt_id=_attempt["attempt_id"],
                    checkpoint_identity=_attempt["checkpoint_identity"],
                )
                if persist_probe is not None:
                    _closed = step in keep_steps
                    persist_probe.save(ckpt_dir_for_step(args.checkpoint_dir, step), step, closed=_closed)
                    if _closed:
                        log_event({"event": "persist_probe_window", "step": step,
                                   "window_start": persist_probe.window_start, "n_steps": persist_probe.n})
                        persist_probe.reset(step)
                if args.checkpoint_keep_last and args.checkpoint_keep_last > 0:
                    prune_checkpoints(
                        args.checkpoint_dir, args.checkpoint_keep_last, protect=keep_steps
                    )
            except Exception as e:
                log_event({
                    "event": "checkpoint_save_failed",
                    "step": step,
                    "error": f"{type(e).__name__}: {e}",
                })

        if yield_now:
            # Hand over: the checkpoint just saved is the resume point. Exit before
            # the end-of-run cleanup, which would delete it.
            if is_main():
                _mq_write_handoff(ckpt_dir_for_step(args.checkpoint_dir, step), step)
            log_event({"event": "multiqueue_yield", "step": step, "exit": MQ_YIELD_EXIT})
            if wandb_run is not None:
                wandb_run.finish()
            dist_cleanup()
            sys.exit(MQ_YIELD_EXIT)

        if step_timer is not None:
            log_event(step_timer.end_step(step))

        if args.halt_after_step is not None and step >= args.halt_after_step:
            log_event({"event": "halt_after_step", "step": step,
                       **({"peak_memory_mb": torch.cuda.max_memory_allocated() / 1024**2,
                           "allocated_memory_mb": torch.cuda.memory_allocated() / 1024**2}
                          if device.type == "cuda" else {})})
            run_completed_cleanly = False          # retain checkpoints
            break

    if grad_proj is not None:
        grad_proj.flush()
    if profiler is not None:
        profiler.stop()
    if wandb_run is not None:
        wandb_run.finish()

    if gauge_rec is not None and is_main():
        gauge_rec.save(args.gauge_log_out, names=gauge_names)      # drift logs first: scoring may fail
        if args.gauge_score_K > 0:
            class _NoStep:
                """Stand-in optimizer: run_one_train_step computes the gradient exactly as in training, no update."""
                def zero_grad(self, set_to_none=True):
                    for A, B in gauge_pairs:
                        A.grad = B.grad = None

                def step(self):
                    pass

            _nostep = _NoStep()
            model.train()                     # gradients as in training (the last eval may have left eval mode)

            def _fresh():
                nonlocal train_iter
                _, _, train_iter, _ = run_one_train_step(
                    model, _nostep, train_iter, train_loader, grad_accum_steps=args.grad_accum_steps,
                    max_grad_norm=args.max_grad_norm, device=device)
            try:
                gauge_rec.score(gauge_pairs, _fresh, args.gauge_score_K)
            except Exception as e:                                  # diagnostic only: keep the drift logs and exit 0
                import traceback
                log_event({"event": "gauge_score_failed", "error": repr(e), "traceback": traceback.format_exc()})
        gauge_rec.save(args.gauge_log_out, names=gauge_names)
        log_event({"event": "gauge_log_saved", "path": args.gauge_log_out, "steps": len(gauge_rec.rows),
                   "score_K": args.gauge_score_K})

    if args.save_final_adapter and is_main():
        from safetensors.torch import save_file
        tensors = {}
        with (sf.at_x() if sf is not None else contextlib.nullcontext()):       # SF ships x
            for A, B, name in collect_lora_pairs_named(model):
                tensors[f"{name}.A"] = A.detach().float().cpu().contiguous()
                tensors[f"{name}.B"] = B.detach().float().cpu().contiguous()
        os.makedirs(os.path.dirname(os.path.abspath(args.save_final_adapter)), exist_ok=True)
        save_file(tensors, args.save_final_adapter, metadata={"step": str(step), "lora_r": str(args.lora_r)})
        log_event({"event": "final_adapter_saved", "path": args.save_final_adapter, "step": step,
                   "n_pairs": len(tensors) // 2})

    if args.save_ema_adapter and is_main():
        if weight_ema is None or weight_ema.n == 0:
            raise ValueError("--save_ema_adapter needs --weight_ema_betas and at least one update")
        from safetensors.torch import save_file
        root, ext = os.path.splitext(args.save_ema_adapter)
        os.makedirs(os.path.dirname(os.path.abspath(args.save_ema_adapter)), exist_ok=True)
        for _b in weight_ema.betas:
            avg = weight_ema.averaged(_b)
            tensors = {}
            for A, B, name in collect_lora_pairs_named(model):
                tensors[f"{name}.A"] = avg[id(A)].float().cpu().contiguous()
                tensors[f"{name}.B"] = avg[id(B)].float().cpu().contiguous()
            path = f"{root}_b{_b:g}{ext}"
            save_file(tensors, path, metadata={"step": str(step), "lora_r": str(args.lora_r), "beta": repr(_b),
                                               "n_avg": str(weight_ema.n)})
            log_event({"event": "ema_adapter_saved", "path": path, "step": step, "beta": _b, "n_avg": weight_ema.n,
                       "n_pairs": len(tensors) // 2})

    # End-of-run checkpoint cleanup. Successful completion deletes the
    # checkpoint dir (it's no longer needed for resume) unless the user
    # opted in via --keep_checkpoints. NaN-abort / target_eval_loss runs
    # are treated as "not cleanly complete" — for the early-target case
    # this is conservative, but the checkpoints are still useful as a
    # warm-start so retaining them costs only disk.
    if (
        args.checkpoint_dir is not None
        and is_main()
        and run_completed_cleanly
        and not args.keep_checkpoints
    ):
        import shutil
        try:
            if keep_steps:
                kept = retain_only_checkpoints(args.checkpoint_dir, keep_steps)
                log_event({"event": "checkpoints_cleaned", "checkpoint_dir": args.checkpoint_dir,
                           "kept_steps": kept})
            else:
                shutil.rmtree(args.checkpoint_dir)
                log_event({
                    "event": "checkpoints_cleaned",
                    "checkpoint_dir": args.checkpoint_dir,
                })
        except OSError as e:
            log_event({
                "event": "checkpoint_cleanup_failed",
                "checkpoint_dir": args.checkpoint_dir,
                "error": f"{type(e).__name__}: {e}",
            })

    # Tear down the distributed process group if we initialized one. No-op
    # in single-process mode.
    dist_cleanup()


if __name__ == "__main__":
    main()
