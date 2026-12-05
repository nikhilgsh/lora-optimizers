"""Dense vs diagonal P, Q (kl-rotdiag-polar-lora) figure.

Plan and evidence: docs/plans/kron_preconditioner_headroom.md. Notebook:
notebooks/kron_preconditioner_headroom.ipynb. Uses the notebook-standard
compare_variants_figure and the paper-plots library's arm matching.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from lora_playground.loader import load_runs
from lora_playground.plotting import arms as _arms
from lora_playground.plotting.labels import canonical_arm_label, canonical_colors
from lora_playground.plotting.figures import compare_variants_figure
from lora_playground.plotting.paper_plots_lib import SIGMA, _canonical_variant_key, cell

# Dense-metric ceiling: does a better P, Q than the diagonal buy loss? Arms go
# through `arms.py` like every panel; labels are what the figure prints.
ROTDIAG_ARMS = {
    "AdamW": _arms.ADAMW,
    "PoLoRA (diagonal P, Q)": _arms.PROTO,
    "Dense P, Q (basis refresh 50)": _arms.ROTDIAG,
    "Dense P, Q, stale basis (refresh 500)": _arms.ROTDIAG_STALE,
    "Diagonal + rank-256 P, Q": _arms.ROTDIAG_RANK256,
    "Diagonal + rank-64 P, Q": _arms.ROTDIAG_RANK64,
    "Dense P, Q on sides <= 2048 only": _arms.ROTDIAG_NARROW,
    "Dense P, Q on 8192-wide sides only": _arms.ROTDIAG_WIDE,
    "Whole metric frozen between refreshes (500)": _arms.ROTDIAG_FROZEN,
    "Shared basis per input stream (q/k/v, gate/up)": _arms.ROTDIAG_SHARE_IN,
    "8192-wide sides: top-256 head + msign tail": _arms.ROTDIAG_SPLIT_WIDE,
}


def rotdiag_headroom_panel(model="meta-llama/Llama-3.2-1B", data_key="openmath",
                           rank=256, horizon=9000):
    """Dense P, Q (kl-rotdiag-polar-lora) against the diagonal protagonist and AdamW.

    The notebook's standard figure (`compare_variants_figure`: final loss vs lr
    and the best-lr trajectory), with `allow_partial=True` so in-flight runs
    draw as trajectories. Arm membership: the canonical labeler for the legacy
    arms (historical runs omit flags added after they ran) plus a check that
    every arm field a run does record matches (the label ignores
    global_batch_size); kl-rotdiag-polar-lora, which the labeler does not know
    and whose runs record every field, matches its predicate directly. Per
    (arm, lr), only the runs launched at the longest horizon are kept, so the
    9000-step relaunches replace the 2000-step go/no-go runs once they log.
    """
    common = cell(model, data_key, rank)
    canon = _canonical_variant_key(common, {k: v for k, v in ROTDIAG_ARMS.items()
                                            if canonical_arm_label(v) is not None})

    import dataclasses
    from lora_playground.optim_config import OptimizerConfig
    defaults = {f.name: f.default for f in dataclasses.fields(OptimizerConfig)}

    def recorded_fields_match(cfg, pred):
        # A field a run does not record ran at its default (it predates the
        # flag), so compare that default -- never treat absence as a wildcard,
        # which let pre-`basis_rank_k` runs into the rank-k arms.
        for k, v in pred.items():
            if k in cfg:
                val = cfg[k]
            elif k in defaults:
                val = defaults[k]
            else:
                continue
            ok = val in v if isinstance(v, (tuple, list, set, frozenset)) else val == v
            if not ok:
                return False
        return True

    labeled = []
    for label, pred in ROTDIAG_ARMS.items():
        if canonical_arm_label(pred) is not None:
            src = [(c, e) for c, e in load_runs(
                where={**common, "optimizer": pred["optimizer"]}, warn_cross_commit=False)
                if canon(c) == label and recorded_fields_match(c, pred)]
        else:
            # Absent fields are treated as their default (a run from before a
            # flag existed ran with the default), so match recorded fields only.
            src = [(c, e) for c, e in load_runs(
                where={**common, "optimizer": pred["optimizer"]}, warn_cross_commit=False)
                if recorded_fields_match(c, pred)]
        src = [(c, e) for c, e in src if any(x.get("eval_loss") is not None for x in e)]
        longest = {}
        for c, _ in src:
            longest[c["lr"]] = max(longest.get(c["lr"], 0), c.get("max_steps") or 0)
        labeled += [({**c, "_rotdiag_arm": label}, e) for c, e in src
                    if (c.get("max_steps") or 0) == longest[c["lr"]]]

    fig, _, _ = compare_variants_figure(
        variants={label: {} for label in ROTDIAG_ARMS}, common_where={},
        ref_label="PoLoRA (diagonal P, Q)", target_label="AdamW",
        sigma_ref=SIGMA, max_steps=horizon, allow_partial=True,
        prefetched_runs=labeled, variant_key=lambda c: c["_rotdiag_arm"],
        colors=canonical_colors(list(ROTDIAG_ARMS)), allow_custom_labels=True,
        suptitle=f"Dense vs diagonal $P, Q$ — {model.split('/')[-1]} {data_key}, $r={rank}$")
    # Close so the inline backend does not draw it a second time next to the
    # returned figure's own display.
    plt.close(fig)
    return fig
