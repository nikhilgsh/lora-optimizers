"""Step-continuous checkpoint save/load for the lora_playground train loop.

Saves PEFT adapter weights + optimizer state (including custom `pair_state` /
`group_state`) + scheduler + step / total_tokens metadata. Used by `train.py`
to resume from SLURM wall-timeouts.

Write/read mechanics live in `ml_utils.checkpoint`: the directory is committed
atomically (`<dir>.tmp` -> fsync -> rename; stale `.tmp`/`.old` siblings are
removed by the next save or prune), and the optimizer payload is streamed one
tensor at a time to `optimizer.pkl` (skeleton) + `optimizer.safetensors`
(tensor bytes) instead of being copied to host memory whole and handed to
`torch.save`, which held one extra host copy of the full optimizer state at
the save peak. The PEFT adapter is streamed the same way into the standard
`adapter/adapter_model.safetensors` that `load_adapter` reads.

Checkpoints written before the port (`optimizer.pt`, a `torch.save` pickle) are
still loaded: `load_optimizer_payload` picks the reader by which file exists.

Normal resume is not bitwise-resumable: by default the sampler is reseeded
with `(seed, step)` so the post-resume trajectory is stochastically continuous
but not identical to an uninterrupted run. Debug resumes can opt in to
restoring checkpointed RNG state and replaying the original dataloader stream.
"""

from __future__ import annotations

import contextlib
import json
import shutil
from pathlib import Path
from typing import Optional

import torch

from ml_utils import checkpoint as _mu


CHECKPOINT_META_SCHEMA_VERSION = 2
CKPT_PREFIX = "ckpt_step"
# Every lora checkpoint -- pre-port and post-port -- writes meta.json inside the
# scratch dir before the atomic rename, so it is the completion marker for
# resolution and pruning. Post-port dirs additionally carry
# `ml_utils.checkpoint.COMPLETE_MARKER`.
CKPT_MARKER = "meta.json"
OPTIM_STATE_NAME = "optimizer"
LEGACY_OPTIM_FILE = "optimizer.pt"


# pair_state: persist EVERY entry. Each optimizer's pair_state schema is its
# own (Adam moments, per-pair step counters, side-channel raw-grad moments
# when diagnostics are on, etc.); listing keys here breaks any optimizer that
# adds new ones. Tensor values get detach/clone/CPU on save.
#
# group_state: persist only the explicit list below. Unlike pair_state, the
# batched optimizers stash scratch buffers (`A_stack`, `B_stack`, gradient
# stacks) and bookkeeping (`gid`, `indices`, shape tuples) here. Scratch is
# refreshed every step; bookkeeping is reconstructed from the live optimizer.
_GROUP_STATE_PERSIST = (
    "m_A", "v_A", "m_B", "v_B",
    "SA_half_inv", "SB_half_inv",
    "v_sigma_A", "v_sigma_B",
    "v_op_geoA", "v_op_geoB",
    "v_XA", "v_XB",
    "v_op_geoA_slots", "v_op_geoB_slots",
    "ssc_c_last_A", "ssc_c_last_B",
)
_GROUP_STATE_PERSIST_PREFIXES = (
    "ssc_c_cached_A",
    "ssc_c_cached_B",
)
# pair_state keys that hold tensor VIEWS into group_state buffers (and must
# not be re-pickled as independent storage). On save we clone them anyway;
# on load we copy_ into the live view, which writes through to the group
# buffer. No special exclusion required for the test-equality semantics.
_PAIR_STATE_SKIP_LOAD = {"_group", "_local_idx"}

# Renamed pair_state keys: old checkpoint key -> current key. Without a
# translation the load loop below takes its "key not in the live state" branch
# and INSERTS the stale key as a new entry, leaving the current buffer at its
# init value — a resume that silently starts its curvature EMAs from scratch
# rather than failing.
#
# The map is read off the OPTIMIZER (`PAIR_STATE_ALIASES` class attribute, see
# `_pair_state_aliases`), not kept as one module-level table, because the same
# key spelling means different things in different optimizers:
# `AdamSOAPPolarProductLoRA` uses `L_A`, `R_B`, `Q_A` and `Q_B` with their
# original SOAP meanings and must never be translated. Scoping the map to the
# class that did the renaming makes that collision unrepresentable instead of
# something a second table has to patch around.


def _pair_state_aliases(optimizer) -> dict:
    """Old-name -> current-name map for THIS optimizer's `pair_state` keys.

    Because pair_state is persisted key by key, renaming a key would strand
    every checkpoint written before the rename — a running sweep would resume
    into a freshly-initialized buffer with no error. An optimizer that renames
    its state declares the translation as a `PAIR_STATE_ALIASES` class
    attribute and load applies it.

    Read off the optimizer instance rather than kept as a module-level table:
    different optimizers spell the same key name to mean different things, so
    the map has to be scoped to the class that renamed it. An optimizer that
    has never renamed a key declares nothing and gets an empty map.
    """
    return dict(getattr(optimizer, "PAIR_STATE_ALIASES", None) or {})


def _pair_state_alias_stages(optimizer) -> tuple:
    """Ordered old-name -> new-name maps for multi-generation migrations.

    Most optimizers need one simultaneous rename and therefore only declare
    ``PAIR_STATE_ALIASES``.  An optimizer with colliding names across multiple
    historical schemas may additionally declare ``PAIR_STATE_ALIAS_STAGES``;
    each stage is then recognized and applied independently in chronological
    order.
    """
    stages = getattr(optimizer, "PAIR_STATE_ALIAS_STAGES", None)
    if stages is None:
        aliases = _pair_state_aliases(optimizer)
        return (aliases,) if aliases else ()
    return tuple(dict(stage) for stage in stages)


def _apply_pair_state_renames(entry, live_keys, aliases):
    """Map a loaded pair_state entry's keys onto the current schema.

    ``aliases`` is either one old -> new map or chronological maps from
    ``_pair_state_alias_stages``. An empty value passes the entry through.

    Each active stage is applied as one simultaneous permutation, never key by key,
    because a name can be retired and current at the same time: the old
    eigenbasis `Q_B` became `U_B` while `Q_B` is now the free Kronecker factor.
    A key-at-a-time "translate it only if the live state lacks it" rule would
    leave that tensor in the wrong slot.

    A stage is active when the entry contains one of that stage's alias keys
    that is absent from the live schema. Separating generations is necessary
    when a live key such as ``Q_B`` had another meaning in an older schema.
    """
    stages = (aliases,) if isinstance(aliases, dict) else tuple(aliases)
    out = entry
    for stage in stages:
        if not stage:
            continue
        old_only = set(stage) - set(live_keys)
        if old_only and old_only & set(out):
            out = {stage.get(k, k): v for k, v in out.items()}
    return out


def _adapter_dir(ckpt_dir: Path) -> Path:
    return ckpt_dir / "adapter"


def _optim_path(ckpt_dir: Path) -> Path:
    """Pre-port (`torch.save`) optimizer payload path."""
    return ckpt_dir / LEGACY_OPTIM_FILE


def _meta_path(ckpt_dir: Path) -> Path:
    return ckpt_dir / "meta.json"


def _restore_value(v, *, device):
    if isinstance(v, torch.Tensor):
        return v.to(device)
    if isinstance(v, list):
        return [_restore_value(x, device=device) for x in v]
    if isinstance(v, tuple):
        return tuple(_restore_value(x, device=device) for x in v)
    if isinstance(v, dict):
        return {k: _restore_value(x, device=device) for k, x in v.items()}
    return v


def capture_rng_state() -> dict:
    """Capture process RNG state for opt-in bitwise-debug resume.

    Keys `python`, `numpy`, `torch_cpu`, `torch_cuda` (per-device list or
    None); see `ml_utils.checkpoint.capture_rng_state`.
    """
    return _mu.capture_rng_state()


def restore_rng_state(rng_state: Optional[dict]) -> dict:
    """Restore a state captured by `capture_rng_state`.

    Returns a small status dict for logging. Missing keys are tolerated so old
    checkpoints remain loadable.
    """
    return _mu.restore_rng_state(rng_state)


def _keep_group_state_key(k, keep_keys):
    if keep_keys is None:
        return True
    return k in keep_keys or any(
        k.startswith(prefix) for prefix in _GROUP_STATE_PERSIST_PREFIXES
    )


def _filter_entries(entries, keep_keys=None):
    """Yield `(key, filtered_dict)` holding the LIVE values (no copies).

    keep_keys=None means "keep all keys" (pair_state semantics — every key is
    meaningful per-optimizer state, no scratch). A non-None whitelist filters
    keys (group_state semantics — must drop scratch buffers).

    No clone is needed to keep views from dragging their backing storage into
    the file: `ml_utils.checkpoint.save_state` writes every tensor as its own
    elements, so a view into a shape-group's stacked buffer costs only the
    view's bytes. Not cloning is what keeps the save from holding a second
    host copy of the whole optimizer state.
    """
    for key, entry in entries:
        yield key, {
            k: v for k, v in entry.items() if _keep_group_state_key(k, keep_keys)
        }


def _peft_adapter_state(bare_model):
    """PEFT's own adapter state dict for the single `default` adapter, or None
    when `bare_model` is not a single-adapter `PeftModel` (the caller then
    falls back to `save_pretrained`). The values are live parameter tensors."""
    try:
        from peft import PeftModel
        from peft.utils import get_peft_model_state_dict
    except ImportError:
        return None
    if not isinstance(bare_model, PeftModel):
        return None
    if list(getattr(bare_model, "peft_config", None) or {}) != ["default"]:
        return None
    return get_peft_model_state_dict(
        bare_model, adapter_name="default", save_embedding_layers="auto")


def _save_adapter(bare_model, adapter_dir: Path) -> None:
    """Write the adapter so `load_adapter` reads it, without a host copy.

    `PeftModel.save_pretrained` serializes through `safetensors.save_file`,
    which first materializes every tensor as a host `bytes` object (one full
    copy of the adapter). Here PEFT still writes its config and model card
    (given an empty state dict, its weight file is trivial), and the weight
    file is then replaced by a streamed one holding the state dict
    `save_pretrained` would have built (same `get_peft_model_state_dict`
    call, same `{"format": "pt"}` metadata).
    """
    state = _peft_adapter_state(bare_model)
    if state is None:
        bare_model.save_pretrained(str(adapter_dir))
        return
    bare_model.save_pretrained(str(adapter_dir), state_dict={})
    _mu.write_safetensors(
        adapter_dir / "adapter_model.safetensors", state,
        metadata={"format": "pt"})


def load_optimizer_payload(path) -> dict:
    """The optimizer payload dict of a checkpoint dir, in either format.

    `path` is a checkpoint dir (or its legacy `optimizer.pt` file). Returns
    `{"pytorch_state", "pair_state"?, "group_state"?, "scheduler"?,
    "rng_state"}` with CPU tensors. Pre-port dirs are read with `torch.load`,
    post-port dirs with `ml_utils.checkpoint.load_state`. Analysis code that
    used to `torch.load(<dir>/optimizer.pt)` calls this instead.
    """
    p = Path(path)
    if p.name == LEGACY_OPTIM_FILE:
        p = p.parent
    if _optim_path(p).is_file():
        # weights_only=False because pair_state contains Python scalars
        # (`step`) alongside tensors; the legacy unpickling path is required.
        return torch.load(_optim_path(p), map_location="cpu", weights_only=False)
    if _mu.has_state(p, OPTIM_STATE_NAME):
        return _mu.load_state(p, name=OPTIM_STATE_NAME, map_location="cpu")
    raise FileNotFoundError(
        f"{p} holds neither {LEGACY_OPTIM_FILE} nor "
        f"{OPTIM_STATE_NAME}.pkl + {OPTIM_STATE_NAME}.safetensors")


def save_checkpoint(
    ckpt_dir,
    *,
    bare_model,
    optimizer,
    scheduler,
    step: int,
    total_tokens: int,
    resume_segment: int,
    cfg_snapshot: dict,
    attempt_id: str | None = None,
    checkpoint_identity: str | None = None,
) -> None:
    """Atomically save a step-continuous checkpoint.

    bare_model: the unwrapped PEFT model (uses save_pretrained for adapter).
    optimizer: standard PyTorch or one of the custom pair/group-state ones.
    """
    ckpt_dir = Path(ckpt_dir)
    with _mu.atomic_checkpoint_dir(
        ckpt_dir, marker_payload={"step": int(step)},
    ) as tmp_dir:
        # 1. PEFT adapter weights only — base model frozen, not saved. A Schedule-Free run saves x (the shipped
        #    point); its z / x and scalars go in `sf_state` and the load recomputes the training point y.
        sf_at_x = getattr(optimizer, "at_x", None) if hasattr(optimizer, "sf_state_dict") else None
        with (sf_at_x() if sf_at_x is not None else contextlib.nullcontext()):
            _save_adapter(bare_model, _adapter_dir(tmp_dir))

        # 2. Optimizer state — stock state_dict + custom pair/group state.
        #    Values are the live objects; save_state streams the tensors. An optimizer with deferred state
        #    (e.g. a staged sketch) completes it first.
        pre = getattr(optimizer, "before_checkpoint_save", None)
        if pre is not None:
            pre()
        state_payload: dict = {"pytorch_state": optimizer.state_dict()}
        if getattr(optimizer, "pair_state", None):
            # Save EVERY key in each pair entry (schema is optimizer-specific).
            state_payload["pair_state"] = dict(
                _filter_entries(optimizer.pair_state.items(), keep_keys=None)
            )
        if getattr(optimizer, "group_state", None):
            state_payload["group_state"] = [
                kept
                for _, kept in _filter_entries(
                    enumerate(optimizer.group_state), _GROUP_STATE_PERSIST
                )
            ]
        if hasattr(optimizer, "sf_state_dict"):
            state_payload["sf_state"] = optimizer.sf_state_dict()
        if scheduler is not None:
            state_payload["scheduler"] = scheduler.state_dict()
        state_payload["rng_state"] = capture_rng_state()
        report = _mu.save_state(tmp_dir, state_payload, name=OPTIM_STATE_NAME)

        # 3. Sidecar JSON with scalar metadata. Written last: its presence is
        #    what marks a ckpt dir complete for resolution and pruning.
        meta = {
            "checkpoint_meta_schema_version": CHECKPOINT_META_SCHEMA_VERSION,
            "optimizer_state_format": _mu.FORMAT,
            "step": int(step),
            "total_tokens": int(total_tokens),
            "resume_segment": int(resume_segment),
            "cfg_snapshot": cfg_snapshot,
            # These two fields make a later resume relationship observable.  They
            # are plain identifiers, not content attestations: load returns what
            # the checkpoint recorded and the run schema decides whether the
            # parent/lineage declaration is complete enough to merge.
            "attempt_id": attempt_id,
            "checkpoint_identity": checkpoint_identity,
        }
        with open(_meta_path(tmp_dir), "w") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
    # 4. On leaving the block, atomic_checkpoint_dir fsyncs tmp_dir and
    #    renames it onto ckpt_dir (an existing ckpt_dir is replaced).
    return report


def _resolve_ckpt_dir(path) -> Optional[Path]:
    """Return the specific ckpt dir to load, or None if nothing usable."""
    return _mu.resolve_checkpoint(path, prefix=CKPT_PREFIX, marker=CKPT_MARKER)


def read_checkpoint(ckpt_dir_or_parent, *, adapter_in_memory: bool = False) -> Optional[dict]:
    """Read a checkpoint into host memory without touching any model/optimizer.

    Returns None when nothing usable resolves (same rule as `load_checkpoint`),
    else `{"ckpt_dir", "meta", "payload", "adapter"}`: `payload` is the
    optimizer payload (`load_optimizer_payload`, CPU tensors) and `adapter` is
    the PEFT adapter state dict on CPU when `adapter_in_memory`, else None (then
    `apply_checkpoint` reads the adapter from disk with `load_adapter`, the
    path `load_checkpoint` has always taken). Callers that apply one read many
    times (lora_playground.branch_driver) pass a deep copy each time:
    `apply_checkpoint` may alias tensors that already sit on the target device.
    """
    ckpt_dir = _resolve_ckpt_dir(ckpt_dir_or_parent)
    if ckpt_dir is None:
        return None
    with open(_meta_path(ckpt_dir)) as fh:
        meta = json.load(fh)
    adapter = None
    if adapter_in_memory:
        from peft.utils import load_peft_weights
        adapter = load_peft_weights(str(_adapter_dir(ckpt_dir)), device="cpu")
    return {"ckpt_dir": ckpt_dir, "meta": meta,
            "payload": load_optimizer_payload(ckpt_dir), "adapter": adapter}


def _load_adapter_state(bare_model, adapter_state) -> None:
    """In-memory twin of `PeftModel.load_adapter(..., adapter_name="default",
    is_trainable=True)` for an adapter that already exists: copy the weights in
    place (`set_peft_model_state_dict`) and apply the same adapter-dtype cast."""
    from peft import set_peft_model_state_dict
    res = set_peft_model_state_dict(bare_model, adapter_state, adapter_name="default")
    missing = [k for k in res.missing_keys if "lora_" in k and "default" in k]
    if missing or res.unexpected_keys:
        raise ValueError(f"adapter state does not fit the model: missing {missing[:4]}, "
                         f"unexpected {list(res.unexpected_keys)[:4]}")
    if hasattr(bare_model.base_model, "_cast_adapter_dtype"):
        bare_model.base_model._cast_adapter_dtype(adapter_name="default", autocast_adapter_dtype=True)


def load_checkpoint(
    ckpt_dir_or_parent,
    *,
    bare_model,
    optimizer,
    scheduler=None,
    restore_rng: bool = False,
) -> Optional[dict]:
    """Resume in place and return the checkpoint's recorded metadata.

    Old checkpoints remain loadable: explicit attempt/lineage fields are
    returned as ``None`` when their sidecar predates schema version 2.
    """
    ckpt = read_checkpoint(ckpt_dir_or_parent)
    if ckpt is None:
        return None
    return apply_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer,
                            scheduler=scheduler, restore_rng=restore_rng)


def apply_checkpoint(
    ckpt: dict,
    *,
    bare_model,
    optimizer,
    scheduler=None,
    restore_rng: bool = False,
) -> dict:
    """Restore a `read_checkpoint` result in place; returns `load_checkpoint`'s metadata dict."""
    ckpt_dir, meta, payload = ckpt["ckpt_dir"], ckpt["meta"], ckpt["payload"]

    # 1. Load adapter weights into the existing "default" slot. is_trainable
    #    True so grads keep flowing on resume.
    if ckpt.get("adapter") is None:
        bare_model.load_adapter(
            str(_adapter_dir(ckpt_dir)),
            adapter_name="default",
            is_trainable=True,
        )
    else:
        _load_adapter_state(bare_model, ckpt["adapter"])

    # 2. Optimizer state, either format (see `load_optimizer_payload`).

    if "pytorch_state" in payload:
        try:
            optimizer.load_state_dict(payload["pytorch_state"])
        except (ValueError, KeyError, TypeError):
            # Custom optimizers carry an empty stock state — mismatch is fine.
            pass

    if "pair_state" in payload and getattr(optimizer, "pair_state", None) is not None:
        aliases = _pair_state_alias_stages(optimizer)
        for i, entry in payload["pair_state"].items():
            dst = optimizer.pair_state.get(i)
            if dst is None:
                continue
            entry = _apply_pair_state_renames(entry, dst.keys(), aliases)
            for k, v in entry.items():
                if k in _PAIR_STATE_SKIP_LOAD:
                    continue
                cur = dst.get(k)
                if isinstance(v, torch.Tensor) and isinstance(cur, torch.Tensor):
                    if v.shape != cur.shape and hasattr(optimizer, "adapt_checkpoint_tensor"):
                        # optimizer-specific reshape of a resumed tensor (e.g. LowRankCurvatureWhitenLoRA with a
                        # smaller lowrank_oversample slices its sketch); None = no adaptation (copy_ then raises)
                        adapted = optimizer.adapt_checkpoint_tensor(i, k, v, cur)
                        v = v if adapted is None else adapted
                    cur.copy_(v.to(cur.device, cur.dtype))
                elif isinstance(v, torch.Tensor):
                    # Optimizer was just constructed but the diagnostic-state
                    # tensors (e.g. `m_A_raw`) weren't allocated because the
                    # builder didn't enable diagnostics this time. Insert the
                    # loaded tensor directly on the device of an existing
                    # pair-state tensor (or CPU if none).
                    ref = next(
                        (t for t in dst.values() if isinstance(t, torch.Tensor)),
                        None,
                    )
                    device = ref.device if ref is not None else "cpu"
                    dst[k] = v.to(device)
                else:
                    dst[k] = v
        # optimizer-specific check of what was restored (e.g. LowRankCurvatureWhitenLoRA refuses floor
        # state its configuration would silently ignore)
        hook = getattr(optimizer, "after_checkpoint_load", None)
        if hook is not None:
            hook()

    if "group_state" in payload and getattr(optimizer, "group_state", None):
        for gid, entry in enumerate(payload["group_state"]):
            if gid >= len(optimizer.group_state):
                break
            dst = optimizer.group_state[gid]
            for k, v in entry.items():
                cur = dst.get(k)
                if isinstance(v, torch.Tensor) and isinstance(cur, torch.Tensor):
                    cur.copy_(v.to(cur.device, cur.dtype))
                elif isinstance(v, torch.Tensor):
                    # Power-iter warm starts (`v_sigma_A`, etc.) may not exist
                    # on the optimizer yet (allocated only after first step).
                    # Place on the same device as the group's m_A buffer.
                    ref = dst.get("m_A")
                    device = ref.device if isinstance(ref, torch.Tensor) else "cpu"
                    dst[k] = v.to(device)
                else:
                    ref = dst.get("m_A")
                    device = ref.device if isinstance(ref, torch.Tensor) else "cpu"
                    dst[k] = _restore_value(v, device=device)

    # Schedule-Free outer state: must be present iff the live optimizer is a ScheduleFreeWrapper. Loaded after
    # the adapter (which holds x) and sets the params to y.
    has_sf = hasattr(optimizer, "load_sf_state_dict")
    if ("sf_state" in payload) != has_sf:
        raise ValueError(
            f"checkpoint {ckpt_dir} {'has' if 'sf_state' in payload else 'lacks'} Schedule-Free state but the "
            f"run has --schedule_free {'on' if has_sf else 'off'}; resuming would change the optimizer")
    if has_sf:
        optimizer.load_sf_state_dict(payload["sf_state"])

    if scheduler is not None and "scheduler" in payload:
        scheduler.load_state_dict(payload["scheduler"])

    rng_state = payload.get("rng_state")
    rng_restore_status = None
    if restore_rng:
        rng_restore_status = restore_rng_state(rng_state)

    return {
        "step": int(meta["step"]),
        "total_tokens": int(meta["total_tokens"]),
        "resume_segment": int(meta["resume_segment"]),
        "ckpt_path": str(ckpt_dir),
        "checkpoint_meta_schema_version": meta.get(
            "checkpoint_meta_schema_version", 1
        ),
        "attempt_id": meta.get("attempt_id"),
        "checkpoint_identity": meta.get("checkpoint_identity"),
        "rng_state": rng_state,
        "rng_state_present": rng_state is not None,
        "rng_restore_status": rng_restore_status,
    }


def _same(live, saved) -> bool:
    return (isinstance(live, torch.Tensor) and live.shape == saved.shape
            and torch.equal(live.detach(), saved.to(live.device, live.dtype)))


def checkpoint_mismatches(ckpt: dict, *, bare_model, optimizer) -> list:
    """Names of live tensors that differ from a `read_checkpoint` result (empty = fully restored).

    Checks the adapter weights (needs `read_checkpoint(adapter_in_memory=True)`),
    the stock optimizer state, every pair_state tensor (after this optimizer's
    key renames) and the persisted group_state tensors."""
    bad = []
    if ckpt.get("adapter") is not None:
        from peft.utils import get_peft_model_state_dict
        live = get_peft_model_state_dict(bare_model, adapter_name="default")
        if set(live) != set(ckpt["adapter"]):
            bad.append("adapter:keys")
        bad += [f"adapter:{k}" for k, v in ckpt["adapter"].items() if k in live and not _same(live[k], v)]
    payload = ckpt["payload"]
    saved_state = (payload.get("pytorch_state") or {}).get("state") or {}
    live_state = optimizer.state_dict()["state"]
    if saved_state and len(saved_state) == len(live_state):
        for pid, entry in saved_state.items():
            for k, v in entry.items():
                if isinstance(v, torch.Tensor) and not _same(live_state[pid].get(k), v):
                    bad.append(f"optimizer.state[{pid}].{k}")
    if "pair_state" in payload and getattr(optimizer, "pair_state", None) is not None:
        aliases = _pair_state_alias_stages(optimizer)
        for i, entry in payload["pair_state"].items():
            dst = optimizer.pair_state.get(i)
            if dst is None:
                continue
            entry = _apply_pair_state_renames(entry, dst.keys(), aliases)
            for k, v in entry.items():
                if k not in _PAIR_STATE_SKIP_LOAD and isinstance(v, torch.Tensor) and not _same(dst.get(k), v):
                    bad.append(f"pair_state[{i}].{k}")
    if "group_state" in payload and getattr(optimizer, "group_state", None):
        for gid, entry in enumerate(payload["group_state"][:len(optimizer.group_state)]):
            dst = optimizer.group_state[gid]
            for k, v in entry.items():
                if isinstance(v, torch.Tensor) and not _same(dst.get(k), v):
                    bad.append(f"group_state[{gid}].{k}")
    return bad


def tensor_fingerprint(obj) -> list:
    """Float64 sums of every tensor in a nested container, in traversal order.

    Cheap proof that an in-memory checkpoint was not mutated by a run that
    restored from it (compare the fingerprint before and after)."""
    out = []
    if isinstance(obj, torch.Tensor):
        out.append(obj.detach().double().sum().item() if obj.numel() else 0.0)
    elif isinstance(obj, dict):
        for k in obj:
            out += tensor_fingerprint(obj[k])
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            out += tensor_fingerprint(x)
    return out


def prune_checkpoints(parent_dir, keep_last: int, protect=()) -> None:
    """Delete all but the latest `keep_last` `ckpt_step{N}` dirs in
    `parent_dir`, and any `.tmp`/`.old` leftovers of killed saves. Steps in
    `protect` (--checkpoint_keep_fracs) are never deleted. Tolerant of
    missing dirs."""
    protect = {int(s) for s in protect}
    if not protect:
        _mu.prune_checkpoints(
            parent_dir, keep_last, prefix=CKPT_PREFIX, marker=CKPT_MARKER)
        return
    found = _mu.list_checkpoints(parent_dir, prefix=CKPT_PREFIX, marker=CKPT_MARKER)
    keep = max(int(keep_last), 0)
    for s, p in found[: max(len(found) - keep, 0)]:
        if s not in protect:
            shutil.rmtree(p, ignore_errors=True)
    _mu.cleanup_incomplete(parent_dir, CKPT_PREFIX)


def retain_only_checkpoints(parent_dir, steps) -> list:
    """Clean-finish cleanup under --checkpoint_keep_fracs: delete every
    `ckpt_step{N}` dir (and leftovers) whose N is not in `steps`. Returns the
    kept steps found on disk."""
    steps = {int(s) for s in steps}
    kept = []
    for s, p in _mu.list_checkpoints(parent_dir, prefix=CKPT_PREFIX, marker=CKPT_MARKER):
        if s in steps:
            kept.append(s)
        else:
            shutil.rmtree(p, ignore_errors=True)
    _mu.cleanup_incomplete(parent_dir, CKPT_PREFIX)
    return kept


def ckpt_dir_for_step(parent_dir, step: int) -> Path:
    return _mu.checkpoint_dir_for_step(parent_dir, step, prefix=CKPT_PREFIX)
