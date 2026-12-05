"""Does a larger residual stream shrink every backward path through the RMSNorms? (docs/notes/sstar_rank_invariance.md §9.)

Root-mean-square norm of the residual stream entering each RMSNorm (every layer's input_layernorm and
post_attention_layernorm, and the final norm), per token, at the base model and at each adapter. An RMSNorm scales the
backward signal by 1/||h||, so a uniform growth of ||h|| by a factor g lowers every tr H_i by about g^2.
Usage: python scripts/analysis/residual_norms.py --adapters r16:<path>,r256:<path> --out <json> [--n_seq 8]
"""
import argparse, json, os, sys
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package: reuse its reader
from projected_snr import load_factors  # noqa: E402
from lora_playground.data import PackingCollator  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--adapters", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
ap.add_argument("--n_seq", type=int, default=8)
a = ap.parse_args()
dev = torch.device("cuda")
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
mods = dict(model.named_modules())
norms = [n for n in mods if n.endswith("layernorm") or n == "model.norm"]
acc = {}
def hook(name):
    def h(mod, inp, out):
        x = inp[0].detach().float()
        acc[name] = acc.get(name, 0.0) + x.square().sum(-1).sqrt().sum().item()
    return h
for n in norms:
    mods[n].register_forward_hook(hook(n))
ds = load_from_disk(os.path.join(a.data_dir, "train"))
dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(0), drop_last=True,
                collate_fn=PackingCollator(seq_length=2048, mask_dtype=torch.float32))
it = iter(dl); seqs = [next(it)["input_ids"] for _ in range(a.n_seq)]
base, out = None, {}
for spec in ["base:none"] + a.adapters.split(","):
    tag, path = spec.split(":", 1)
    if path != "none":
        fac = load_factors(path, dev)
        if base is None:
            base = {n: mods[n].weight.data.clone() for n in fac}
        for n in fac:
            mods[n].weight.data.copy_(base[n] + fac[n][0] @ fac[n][1])
    acc.clear(); ntok = 0
    with torch.no_grad():
        for s in seqs:
            model.model(input_ids=s.to(dev)); ntok += s.shape[1]
    out[tag] = {n: acc[n] / ntok for n in norms}
    print(tag, "final", round(out[tag]["model.norm"], 2), flush=True)
json.dump(out, open(a.out, "w"), indent=1)
print("RESIDUAL_NORMS_OK", a.out)
