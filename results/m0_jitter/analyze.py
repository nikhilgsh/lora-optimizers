"""M0 jitter read-out from the two score.py JSONs (X = lin_cand_l1_lr0.12, Y = lin_cand_lr0.12).

L(p) = token-mean CE over the 50 fixed batches at point p; excess = L(last) - L(w̄); X - Y differences paired
on the same batches. Halves: even / odd batch index (25 + 25 batches, jfun_accum.py's split); SE of a full-set
quantity = |h0 - h1| / 2. Prints the table, the half-split noise and the verdict (pre-registered rule, b·η = +4.4e-3).
usage: python analyze.py [--bar bar_fac|bar_W] [--split train|eval]
"""
import argparse
import json

D = "/mnt/home/nghosh/lora/results/m0_jitter"
BETA = 5.66e-3 * (1 - 2000 / 9000)      # b·η at step 2000


def L(rows, sel=None):
    idx = range(len(rows)) if sel is None else [i for i in range(len(rows)) if i % 2 == sel]
    return sum(rows[i][0] for i in idx) / sum(rows[i][1] for i in idx)


def quantities(sx, sy, bar, split, sel):
    q = {}
    for tag, s in (("X", sx), ("Y", sy)):
        P = s["points"]
        q[tag] = dict(ckpt=L(P["ckpt"][split], sel), last=L(P["last"][split], sel), bar=L(P[bar][split], sel))
        q[tag]["excess"] = q[tag]["last"] - q[tag]["bar"]
    q["d"] = {k: q["X"][k] - q["Y"][k] for k in q["X"]}
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bar", default="bar_fac")
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    sx = json.load(open(f"{D}/lin_cand_l1_lr0.12.score.json"))
    sy = json.load(open(f"{D}/lin_cand_lr0.12.score.json"))
    full = quantities(sx, sy, a.bar, a.split, None)
    h = [quantities(sx, sy, a.bar, a.split, k) for k in (0, 1)]
    se = {k: abs(h[0]["d"][k] - h[1]["d"][k]) / 2 for k in full["d"]}
    se_arm = {t: {k: abs(h[0][t][k] - h[1][t][k]) / 2 for k in full[t]} for t in ("X", "Y")}
    print(f"split={a.split} bar={a.bar}  b·η(2000) = {BETA:+.2e}")
    print("arm | L(w_2000) | L(w_last) | L(w̄) | excess")
    for t, name in (("X", "lin_cand_l1_lr0.12"), ("Y", "lin_cand_lr0.12"), ("d", "X − Y")):
        r = full[t]
        print(f"{name} | {r['ckpt']:.5f} | {r['last']:.5f} | {r['bar']:.5f} | {r['excess']:+.2e}" if t != "d" else
              f"{name} | {r['ckpt']:+.2e} | {r['last']:+.2e} | {r['bar']:+.2e} | {r['excess']:+.2e}")
    print("half-split (even | odd) of X − Y and SE = |h0−h1|/2:")
    for k in ("ckpt", "last", "bar", "excess"):
        print(f"  {k}: {h[0]['d'][k]:+.2e} | {h[1]['d'][k]:+.2e}  SE {se[k]:.1e}")
    print("per-arm excess halves: " + ", ".join(f"{t} {h[0][t]['excess']:+.2e} | {h[1][t]['excess']:+.2e} "
                                                f"(SE {se_arm[t]['excess']:.1e})" for t in ("X", "Y")))
    dE, gl, gb = full["d"]["excess"], full["d"]["last"], full["d"]["bar"]
    c1 = dE > 0 and BETA / 2 <= dE <= 2 * BETA
    c2 = gb < 0.5 * gl
    if c1 and c2:
        v = "PASS"
    elif abs(dE) < 2 * se["excess"]:
        v = "FAIL"
    else:
        v = "MIXED"
    print(f"VERDICT {v}: Δexcess = {dE:+.2e} (target {BETA:+.2e}, window [{BETA/2:.1e}, {2*BETA:.1e}], SE {se['excess']:.1e}); "
          f"gap at w̄ {gb:+.2e} vs 0.5 × gap at w_last {0.5*gl:+.2e} -> cond1 {c1}, cond2 {c2}")


if __name__ == "__main__":
    main()
