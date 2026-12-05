"""scripts/diag/head_block_score.py scoring on a synthetic payload (CPU): the oracles order as they must and a realized
metric equal to the truth scores KL 0 and zero step error."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/diag"))
import head_block_score as hbs  # noqa: E402
from structure_kl import damp  # noqa: E402


def _pay(arm, Ttrue, real, r=4, M=40, accum=4):
    g = torch.Generator().manual_seed(0 if arm == "on" else 1)
    d = Ttrue.shape[0]
    L = torch.linalg.cholesky(Ttrue)
    gs = [(L @ torch.randn(d, r, generator=g, dtype=torch.float64)) for _ in range(M)]           # microbatch g_B (d x r)
    acc = {}
    for h in (0, 1):
        sub = gs[h::2]
        acc[f"0|HB{h}"] = sum(x @ x.T for x in sub)
        acc[f"0|SB{h}"] = sum(sub)
    meta = dict(M=M, accum=accum, lora_r=r, delta=1e-4, step=600, names={0: (3, "q_proj")}, head_block_base=arm)
    return dict(meta=meta, acc=acc, realized={"0|B": real})


def test_score_and_summary(tmp_path):
    torch.manual_seed(0)
    d = 128
    X = torch.randn(d, 3 * d, dtype=torch.float64)
    T = X @ X.T / (3 * d)
    blocks = torch.block_diag(T[:64, :64], T[64:, 64:])
    pon, poff = _pay("on", T, blocks.float()), _pay("off", T, torch.diag(T.diagonal()).float())
    pa, pb = tmp_path / "on.pt", tmp_path / "off.pt"
    torch.save(pon, pa)
    torch.save(poff, pb)
    out = tmp_path / "s.json"
    hbs.score(SimpleNamespace(acc=f"on={pa},off={pb}", out=str(out)))
    R = json.load(open(out))
    assert len(R["rows"]) == 2
    for r in R["rows"]:
        k = {n: v["kl"] for n, v in r["scores"].items()}
        assert k["head_r256"] <= k["head"] + 1e-6 and k["orc256"] <= k["diagT"] + 1e-6
        assert k["hblk"] < k["nys"]                     # block-diag of the generating T beats its diagonal
    txt = tmp_path / "s.txt"
    hbs.summarize(SimpleNamespace(json=str(out), logs="", out=str(txt)))
    assert "GATE VERDICT" in txt.read_text()


def test_truth_metric_scores_zero():
    torch.manual_seed(1)
    d = 128
    X = torch.randn(d, 3 * d, dtype=torch.float64)
    T = X @ X.T / (3 * d)
    G = torch.randn(d, 4, dtype=torch.float64)
    sc = hbs.score_one(T, G, "B", 1e-4, {"self": damp(T, 1e-4)})
    assert abs(sc["self"]["kl"]) < 1e-6 and sc["self"]["lin"] < 1e-9 and sc["self"]["polar"] < 1e-9
