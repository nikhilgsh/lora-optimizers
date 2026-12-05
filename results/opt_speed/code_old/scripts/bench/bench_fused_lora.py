"""Fused LoRA (lorakit.layers.fused_lora) vs stock PEFT: equivalence and timing.

Production config: Llama-3.2-1B, all-linear, r=alpha=256, dropout 0, bf16 base
(fp32 adapters, PEFT autocast), sdpa, packed_v1.1 seq 2048, micro-batch 4,
torch.compile default, TF32 on. Model built through build_peft_model.

  --mode equiv : one real micro-batch; loss and dA/dB of every LoRA module under
                 PEFT eager (reference), PEFT compiled (noise floor), and the fused
                 arms. Per module type, max over layers of ||g - g_ref|| / ||g_ref||.
  --mode time  : one arm (--arm off|bf16|fp32), compile on; fwd+bwd only (no
                 optimizer step) for B16 (accum 4) and B128 (accum 32); synced
                 per-step wall, median over --steps timed steps after warmup;
                 peak allocated memory over the timed steps.
Writes one JSON line per result to --out.
"""
import argparse
import json
import os
import statistics
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground.data import PackingCollator
from lora_playground.training_kernel import batch_to_device, build_peft_model
from lorakit.layers.fused_lora import (
    apply_fused_lora, fused_call_counts, remove_fused_lora)

MODULE_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def emit(out, rec):
    print(json.dumps(rec), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def build(args, fused, compile_):
    torch._dynamo.reset()
    return build_peft_model(
        model_name=args.model, training_mode="lora", target_modules="all-linear",
        lora_r=args.r, lora_alpha=args.r, lora_dropout=0.0, dtype=torch.bfloat16,
        attn_implementation="sdpa", compile_mode="default" if compile_ else None,
        fused_lora=fused, device=torch.device("cuda"))


def batches(args, n):
    ds = load_from_disk(os.path.join(args.data_dir, "train"))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, drop_last=True,
                    collate_fn=PackingCollator(seq_length=2048, mask_dtype=torch.bfloat16),
                    num_workers=0, pin_memory=True)
    out = []
    for b in dl:
        out.append(b)
        if len(out) == n:
            return out


def lora_grads(model):
    g = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            g[n] = p.grad.detach().float().clone()
    return g


def fwd_bwd(train_model, bare, batch):
    bare.zero_grad(set_to_none=True)
    loss = train_model(**batch).loss
    loss.backward()
    torch.cuda.synchronize()
    return loss.item(), lora_grads(bare)


def compare(g, ref):
    per = {}
    for n in ref:
        mt = next(t for t in MODULE_TYPES if f".{t}." in n)
        fac = "A" if "lora_A" in n else "B"
        rel = ((g[n] - ref[n]).norm() / ref[n].norm().clamp_min(1e-30)).item()
        key = f"{mt}.{fac}"
        per[key] = max(per.get(key, 0.0), rel)
    return per


def run_equiv(args):
    torch.manual_seed(0)
    batch = batch_to_device(batches(args, 1)[0], torch.device("cuda"))
    peft = build(args, "off", False)
    bare = peft.bare_model
    bare.train()
    # B = 0 at PEFT init makes dA = 0; give B a realistic non-zero value.
    with torch.no_grad():
        g = torch.Generator(device="cuda").manual_seed(1)
        for n, p in bare.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g, device="cuda") * args.b_std)
    l_ref, g_ref = fwd_bwd(bare, bare, batch)
    emit(args.out, {"kind": "equiv", "arm": "peft_eager(ref)", "loss": l_ref})
    arms = [("peft_compiled", "off", True), ("fused_fp32_eager", "fp32", False),
            ("fused_bf16_eager", "bf16", False), ("fused_fp32_compiled", "fp32", True),
            ("fused_bf16_compiled", "bf16", True)]
    for name, mode, comp in arms:
        torch._dynamo.reset()
        remove_fused_lora(bare)
        if mode != "off":
            apply_fused_lora(bare, mode=mode)
            counts = fused_call_counts(bare)
            assert counts["mlp_fused"] == 16 and counts["attn_fused"] == 16, counts
        tm = torch.compile(bare) if comp else bare
        loss, gr = fwd_bwd(tm, bare, batch)
        per = compare(gr, g_ref)
        emit(args.out, {"kind": "equiv", "arm": name, "loss": loss,
                        "loss_rel_diff": abs(loss - l_ref) / abs(l_ref),
                        "max_rel_grad_diff": per,
                        "worst": max(per.values())})


def run_time(args):
    dev = torch.device("cuda")
    mbs = batches(args, 32)
    peft = build(args, args.arm, True)
    bare, tm = peft.bare_model, peft.train_model
    bare.train()
    if args.arm != "off":
        counts = fused_call_counts(bare)
        assert counts["mlp_fused"] == 16 and counts["attn_fused"] == 16, counts
        print(f"# VERDICT fused path active: {counts}", flush=True)
    else:
        assert not any(type(m).__name__.startswith("FusedLoRA") for m in bare.modules())
        print("# VERDICT stock PEFT path (no fused modules)", flush=True)
    i = 0

    def step(accum):
        nonlocal i
        bare.zero_grad(set_to_none=True)
        for _ in range(accum):
            b = batch_to_device(mbs[i % len(mbs)], dev)
            i += 1
            (tm(**b).loss / accum).backward()

    for label, accum, warm in (("B16", 4, args.warmup_b16), ("B128", 32, args.warmup_b128)):
        for _ in range(warm):
            step(accum)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(args.steps):
            t0 = time.perf_counter()
            step(accum)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        q = statistics.quantiles(ts, n=4)
        emit(args.out, {
            "kind": "time", "arm": args.arm, "batch": label, "accum": accum,
            "micro_batch": args.batch_size, "seq": 2048, "r": args.r,
            "steps": len(ts), "median_s": statistics.median(ts),
            "q1_s": q[0], "q3_s": q[2], "min_s": min(ts),
            "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["equiv", "time"], required=True)
    ap.add_argument("--arm", default="off", choices=["off", "bf16", "fp32"])
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup_b16", type=int, default=5)
    ap.add_argument("--warmup_b128", type=int, default=1)
    ap.add_argument("--b_std", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    (run_equiv if args.mode == "equiv" else run_time)(args)


if __name__ == "__main__":
    main()
