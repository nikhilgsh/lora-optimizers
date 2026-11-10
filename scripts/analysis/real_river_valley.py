"""River-valley geometry test on drained e9 adapters (Qwen2.5-0.5B): is the progress direction flat and the floor
direction steep?

At the drained adapter BA_a (lower rate) of each rank:
  P = BA_b,drained - BA_a,drained   (progress a 2x rate buys, floor removed)
  D = BA_a,pre - BA_a,drained       (the floor displacement the drain removed)
Held-out loss curvature along each unit direction, k_X = [L(W + hX) - 2L(W) + L(W - hX)] / h^2 with
h = frac * ||X||_F, plus the slope along each, s_X = [L(W + hX) - L(W - hX)] / 2h.
River valley predicts k_P << k_D. Same eval batches throughout.
Usage: python scripts/analysis/real_river_valley.py --out results/real_river/e9_river_valley.json"""
import argparse, json, os, re
import torch
from datasets import load_from_disk
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from lora_playground.data import PadToMaxCollator

C = "/mnt/ceph/users/nghosh/lora_ckpt/e9_drained_adapters_qwen05/task_{}_{}.safetensors"
PAIRS = {16: (0, 1), 256: (2, 3)}


def merged(path, dev):
    sd = load_file(path)
    return {re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", ""): sd[k[:-2] + ".B"].to(dev) @ sd[k].to(dev)
            for k in sd if k.endswith(".A")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_qwen25")
    ap.add_argument("--n_batches", type=int, default=24); ap.add_argument("--fracs", default="0.25,0.5")
    ap.add_argument("--spec", action="append", default=None,
                    help="rank:adapter_dir:task_a:task_b (lower, upper rate); repeatable. Default: the e9 r16 and r256 pairs.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = torch.device("cuda")
    specs = ([(int(r), d + "/task_{}_{}.safetensors", int(ia), int(ib)) for r, d, ia, ib in (x.split(":") for x in a.spec)]
             if a.spec else [(r, C, ia, ib) for r, (ia, ib) in PAIRS.items()])
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    mods = dict(model.named_modules()); base = {}
    ds = load_from_disk(os.path.join(a.data_dir, "eval"))
    dl = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=PadToMaxCollator(seq_length=2048, pad_token_id=tok.pad_token_id or tok.eos_token_id))
    batches = [{k: v.to(dev) for k, v in b.items()} for _, b in zip(range(a.n_batches), dl)]

    @torch.no_grad()
    def L(delta):
        for n, Dw in delta.items():
            W = mods[n].weight
            if n not in base:
                base[n] = W.data.clone()
            W.data.copy_(base[n] + Dw)
        tot, cnt = 0.0, 0
        for b in batches:
            lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
            lb = b["labels"][:, 1:]; m = lb != -100
            tot += torch.nn.functional.cross_entropy(lg[m], lb[m], reduction="sum").item(); cnt += int(m.sum())
        return tot / cnt

    res = {}
    for r, Cr, ia, ib in specs:
        Wa, Wb, Wpre = merged(Cr.format(ia, "drained"), dev), merged(Cr.format(ib, "drained"), dev), merged(Cr.format(ia, "pre"), dev)
        dirs = {"P": {n: Wb[n] - Wa[n] for n in Wa}, "D": {n: Wpre[n] - Wa[n] for n in Wa}}
        L0 = L(Wa); rec = {"L0": L0}
        for name, X in dirs.items():
            nrm = sum(v.square().sum().item() for v in X.values()) ** 0.5
            rec[name] = {"norm": nrm}
            for f in [float(x) for x in a.fracs.split(",")]:
                h = f * nrm
                Lp = L({n: Wa[n] + f * X[n] for n in Wa}); Lm = L({n: Wa[n] - f * X[n] for n in Wa})
                rec[name][f"k_f{f:g}"] = (Lp - 2 * L0 + Lm) / h ** 2
                rec[name][f"slope_f{f:g}"] = (Lp - Lm) / (2 * h)
            rec[name]["L_full"] = L({n: Wa[n] + X[n] for n in Wa}) - L0
        res[r] = rec
        print(f"r{r}: |P| {rec['P']['norm']:.3f} |D| {rec['D']['norm']:.3f} | curvature k_P " +
              " ".join(f"{rec['P'][k]:.4g}" for k in rec['P'] if k.startswith('k_')) + " k_D " +
              " ".join(f"{rec['D'][k]:.4g}" for k in rec['D'] if k.startswith('k_')) +
              f" | dL(+P) {rec['P']['L_full']:+.5f} dL(+D) {rec['D']['L_full']:+.5f}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
