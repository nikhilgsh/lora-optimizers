"""Isotropy of segment displacements in the END metric: X = A_t1 − A_t0 (and B), measured in Q̂_t1 (P̂_t1)."""
import torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
src = open(Path(__file__).parent / "wbal2.py").read()
exec(src.split("for step in sys.argv")[0].replace('A0 = {', 'A0x = {'))          # helpers: gram, iso, mods, root
def ad_at(s): return load_file(str(root / f"ckpt_step{s}" / "adapter" / "adapter_model.safetensors"))
for t0, t1 in ((844, 1125), (562, 1125), (281, 562), (112, 281)):
    st = mc.load_state(root / f"ckpt_step{t1}", name="optimizer")["pair_state"]; a0, a1 = ad_at(t0), ad_at(t1); rows = []
    for i in range(len(st)):
        l, m = divmod(i, 7); e = st[i]; tag = f"layers.{l}.{mods[m]}"
        kA = next(k for k in a1 if f"{tag}.lora_A" in k); kB = kA.replace("lora_A", "lora_B")
        dA, dB = (a1[kA] - a0[kA]).float(), (a1[kB] - a0[kB]).float()
        G = torch.randn_like(dA)
        rows.append(dict(iso_dA=iso(gram(dA, e["Q"].float(), e, "A")), iso_rand_A=iso(gram(G, e["Q"].float(), e, "A")),
                         iso_dB=iso(gram(dB.T, e["P"].float(), e, "B")), iso_rand_B=iso(gram(torch.randn_like(dB.T), e["P"].float(), e, "B"))))
    print(f"{t0}->{t1}", "  ".join(f"{k} {np.median([r[k] for r in rows]):.2f}" for k in rows[0]))
