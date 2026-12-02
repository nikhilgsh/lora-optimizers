"""Inventory openmath Llama-3.2-1B r256 records: schedule fields, batch, steps, seed (CPU, logs only)."""
import warnings, collections
warnings.filterwarnings("ignore")
from lora_playground.loader import load_records
recs = load_records(equals=dict(model_name="meta-llama/Llama-3.2-1B", lora_r=256))
c = collections.Counter()
for r in recs:
    cfg = dict(r.cfg) if hasattr(r, "cfg") else dict(r.raw_config)
    if "openmath" not in str(cfg.get("data_dir")).lower(): continue
    ev = [h["step"] for h in r.history if h.get("event") == "eval" and "eval_loss" in h]
    c[(cfg.get("max_steps"), cfg.get("batch_size"), cfg.get("grad_accum_steps"), cfg.get("lr_scheduler_type"),
       cfg.get("lr_decay_type"), cfg.get("lr_decay_frac"), cfg.get("warmup_steps"), max(ev) if ev else None)] += 1
for k, v in sorted(c.items(), key=lambda kv: str(kv[0])): print(v, k)
