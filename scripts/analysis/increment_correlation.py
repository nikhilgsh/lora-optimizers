"""Is the sqrt(T) growth of the adapter a random walk or a drift? (docs/notes/sstar_rank_invariance.md §9.)

From adapters saved every K steps along one run (PEFT adapter_model.safetensors per step), with M_s = B A per adapted
matrix at step s, increments d_k = M_{s_{k+1}} - M_{s_k} (concatenated over matrices):
  cos(d_k, d_{k+1})   near 0 for a random walk whose steps decorrelate within K steps, clearly positive for a drift;
  ||d_k||             constant for a random walk at constant step size, falling for a drift that slows down.
Usage: python scripts/analysis/increment_correlation.py <dir with step<N>/adapter_model.safetensors> [...]
"""
import glob
import math
import os
import re
import sys

import torch
from safetensors.torch import load_file


def merged(path):
    sd = load_file(path)
    out = {}
    for k, v in sd.items():
        m = re.match(r"(.*)\.lora_A(?:\.default)?\.weight$", k)
        if m:
            b = sd[k.replace("lora_A", "lora_B")]
            out[m.group(1)] = (b.double() @ v.double())
    assert out, f"no lora_A/lora_B pairs in {path}"
    return out


def main():
    for d in sys.argv[1:]:
        steps = sorted(int(re.search(r"step(\d+)$", p).group(1)) for p in glob.glob(os.path.join(d, "step*")))
        Ms = {s: merged(os.path.join(d, f"step{s}", "adapter_model.safetensors")) for s in steps}
        names = sorted(Ms[steps[0]])
        vec = lambda M: torch.cat([M[n].flatten() for n in names])
        V = {s: vec(Ms[s]) for s in steps}
        inc = [(steps[i], steps[i + 1], V[steps[i + 1]] - V[steps[i]]) for i in range(len(steps) - 1)]
        print(f"{d}: steps {steps}")
        print("  ||Delta_s||_F:", " ".join(f"{s}:{V[s].norm():.1f}" for s in steps))
        print("  ||increment||:", " ".join(f"{a}-{b}:{x.norm():.1f}" for a, b, x in inc))
        cos = lambda x, y: (x @ y / (x.norm() * y.norm())).item()
        print("  cos(successive increments):", " ".join(f"{inc[i][1]}:{cos(inc[i][2], inc[i + 1][2]):+.3f}" for i in range(len(inc) - 1)))
        print("  cos(increment, first increment):", " ".join(f"{b}:{cos(x, inc[0][2]):+.3f}" for a, b, x in inc[1:]))
        print("  cos(increment, displacement at its start):", " ".join(f"{a}:{cos(x, V[a]):+.3f}" for a, b, x in inc))


if __name__ == "__main__":
    main()
