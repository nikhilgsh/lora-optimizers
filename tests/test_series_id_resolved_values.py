"""Series identity compares the values a run executed, not how a producer
spelled them.

The failure these guard: Adam seeds 1-4 of one paper setting logged
``betas=[0.9, 0.999]`` while seed 0 of the same configuration logged
``betas=[None, None]`` (both with ``beta1=0.9, beta2=0.999``), so the Adam arm
split into two series and `assert_label_discriminates` refused to draw the
figure. The mirror-image failure -- a real beta2 change merging into the
baseline -- is the AdamW beta2-grid incident `plotting.arms` was written for,
so every test that asserts a merge is paired with one that asserts a split.
"""
from lora_playground.plotting.dedup import series_id

BASE = {"optimizer": "adamw", "lora_r": 256, "lr": 1e-4,
        "beta1": 0.9, "beta2": 0.999}


def test_unresolved_and_explicit_default_betas_are_one_series():
    legacy = dict(BASE, betas=[None, None])
    explicit = dict(BASE, betas=[0.9, 0.999])
    assert series_id(legacy) == series_id(explicit) == series_id(BASE)


def test_off_default_beta2_still_splits():
    explicit = dict(BASE, betas=[0.9, 0.999])
    grid = dict(BASE, beta2=0.99, betas=[0.9, 0.99])
    assert series_id(grid) != series_id(explicit)


def test_packed_value_fills_an_unrecorded_part():
    """Only the packed field records beta2: its value must still split."""
    grid = {k: v for k, v in BASE.items() if k != "beta2"}
    grid["betas"] = [0.9, 0.99]
    assert series_id(grid) != series_id(dict(BASE, betas=[0.9, 0.999]))


def test_disagreeing_packed_and_part_split_rather_than_merge():
    """An inconsistent record keeps the packed field, so it cannot pool."""
    inconsistent = dict(BASE, betas=[0.9, 0.99])      # beta2 field says 0.999
    assert series_id(inconsistent) != series_id(BASE)


def test_all_none_container_is_absent_but_partial_none_is_not():
    a = dict(BASE, imagined_pair=[None, None])
    b = dict(BASE, imagined_pair=[None, 3])
    assert series_id(a) == series_id(BASE)
    assert series_id(b) != series_id(BASE)
