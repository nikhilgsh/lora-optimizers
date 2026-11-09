"""Per merged fan-out config: S* r256/r16, eta* ratio, and r256/r16 at matched S of probe cost b and progress -a; a/b ratio; Lmin ratio; t* at best."""
import json, sys, numpy as np
print(f"{'config':22s} {'S*r':>5s} {'eta*r':>6s} {'b@S':>5s} {'-a@S':>5s} {'a/b':>5s} {'Lmin r':>7s} tp16 tp256")
for n in sys.argv[1:]:
    d = json.load(open(f"results/toy/fan/{n}.json"))["res"]; F = {}
    for r in ("16", "256"):
        x = d[r]; S = np.array(x["Sbar"]); A = -np.array(x["a"]); B = np.array(x["b"]); ok = (A > 0) & (B > 0)
        F[r] = (np.log(S[ok]), np.log(A[ok]), np.log(B[ok]))
    lo = max(F["16"][0].min(), F["256"][0].min()); hi = min(F["16"][0].max(), F["256"][0].max()); g = np.linspace(lo, hi, 7)
    I = lambda s, y: np.interp(g, *zip(*sorted(zip(s, y))))
    rb = np.median(np.exp(I(F["256"][0], F["256"][2]) - I(F["16"][0], F["16"][2])))
    ra = np.median(np.exp(I(F["256"][0], F["256"][1]) - I(F["16"][0], F["16"][1])))
    tp = [d[r]["tstar_probe"][d[r]["i_best"]] for r in ("16", "256")]
    print(f"{n:22s} {d['256']['S_star']/d['16']['S_star']:5.2f} {d['256']['eta_star']/d['16']['eta_star']:6.2f} {rb:5.2f} {ra:5.2f} {ra/rb:5.2f} "
          f"{d['256']['Lmin']/d['16']['Lmin']:7.3f} {tp[0]:.2f} {tp[1]:.2f} {'EDGE' if d['16']['edge'] or d['256']['edge'] else ''}")
