"""Offline replay of acceptance rules for the non-myopic step along d1 from the curves and per-update pieces written by
scripts/diag/dmm_dirs_diag.py (CPU, no rows needed). θ is restricted to that script's grid.

At each event (the closing step of a window, or a scoring step inside it) a rule sees, for every candidate c (the refit
at a grid θ, or "sk" = polon's own sketch pair with no re-extraction), the forward estimate Ĵ(c) on subsets of the
window's updates, with polon's Y / level / shrink fitted on the fit subset:
  thirds   fit on the first third, θ and family chosen on the second, acceptance on the third      (dmm_dirs d1_nm)
  halves   fit and choice on the even updates, acceptance on the odd ones
Rule options:
  search   local: walk the grid from the current θ while Ĵ on the choice subset decreases (Nelder-Mead's basin, exact on
           the grid);  global: the grid's argmin
  ref      refit: the acceptance compares against the refit at the current θ (dmm_dirs: at θ = 0 that is NOT what is
           deployed, polon's own pair is);  deployed: against the candidate that is deployed, and "sk" is a candidate
  default  inherit: at a refresh the new snapshot is deployed at the inherited θ;  own: θ is not carried, the new
           snapshot starts from polon's own pair and a refit is deployed only once accepted on updates after the refresh
  accept   gt0: improvement on the acceptance subset > 0;  se: improvement > its own delete-one-update jackknife
           standard error (paired: both candidates on the same deleted update)
Scores are the held-out J× (pair 4, 5) of what the rule deploys at steps 128 / 200 (fresh: the new snapshot at the
inherited θ with the inherited family state) and 250 / 300.

    python scripts/diag/dmm_dirs_rule.py --diag results/dmm_dirs_diag --pieces <dir> --out results/dmm_dirs_diag/rules.json
"""
import argparse
import itertools
import json
import math
import os

import torch

SIDES = ("3.down_proj.A", "3.v_proj.B", "3.up_proj.B", "3.gate_proj.B", "3.q_proj.A", "3.q_proj.B")


def jhat(pc, idx, om, s0, d):
    idx = torch.as_tensor(idx)
    o = om[idx].double()
    o = o / o.sum()
    c2 = 1.0 - o.square().sum()
    Q = pc["Q"][idx][:, idx]
    f = s0 * (o @ pc["t"][idx]) + pc["trye"]
    q = s0 ** 2 * (o @ Q @ o - (o.square() * Q.diagonal()).sum()) / c2 + 2 * s0 * (o @ pc["a"][idx]) + pc["tryeye"]
    return float(1.0 - f / (d * q).sqrt())


class Event:
    def __init__(self, rec, pc):
        self.rec, self.pc = rec, pc
        self.om, self.s0, self.d, self.grid = pc["om"], pc["s0"], pc["d"], pc["grid"]
        n = len(self.om)
        thirds = [list(range(i, n, 3)) for i in range(3)]
        self.split = dict(thirds=(thirds[1], thirds[2]), halves=(list(range(0, n, 2)), list(range(1, n, 2))))
        self._c = {}

    def lst(self, c, scheme):
        return self.pc[f"sk_{scheme}"] if c == "sk" else self.pc[scheme][c]

    def choose(self, c, scheme):
        """(Ĵ on the choice subset minimized over the three family states, the state's index); None if no refit."""
        key = (c, scheme)
        if key not in self._c:
            l = self.lst(c, scheme)
            if l is None:
                self._c[key] = None
            else:
                js = [jhat(p, self.split[scheme][0], self.om, self.s0, self.d) for p in l]
                js = [j if math.isfinite(j) else math.inf for j in js]
                i = min(range(3), key=lambda k: js[k])
                self._c[key] = (js[i], i)
        return self._c[key]

    def accept(self, c0, c1, scheme):
        """(improvement of c1 over c0 on the acceptance subset, its paired delete-one-update jackknife s.e.)."""
        idx = self.split[scheme][1]
        p0, p1 = self.lst(c0, scheme)[self.choose(c0, scheme)[1]], self.lst(c1, scheme)[self.choose(c1, scheme)[1]]
        diff = lambda ii: jhat(p0, ii, self.om, self.s0, self.d) - jhat(p1, ii, self.om, self.s0, self.d)
        full = diff(idx)
        loo = torch.tensor([diff(idx[:i] + idx[i + 1:]) for i in range(len(idx))], dtype=torch.float64)
        n = len(idx)
        return full, float(((n - 1) / n * (loo - loo.mean()).square().sum()).sqrt())

    def held(self, c, name="x45"):
        return self.rec["sk"][name] if c == "sk" else self.rec["curves"][name][c]


def run_rule(events, fresh, grid, scheme, search, ref, accept, default="inherit"):
    i0 = grid.index(0.0)
    cur, path, scores, start = "sk", [], {}, i0
    for ev in events:
        t = ev.rec["step"]
        base = start if cur == "sk" else cur            # the grid index the search starts from
        refc = cur if ref == "deployed" else base
        val = lambda c: math.inf if ev.choose(c, scheme) is None else ev.choose(c, scheme)[0]
        if search == "global":
            best = min(range(len(grid)), key=val)
        else:
            best = base
            for stp in (-1, 1):
                j = base
                while 0 <= j + stp < len(grid) and val(j + stp) < val(j):
                    j += stp
                if val(j) < val(best):
                    best = j
        if ref == "deployed" and val("sk") <= val(best):
            best = "sk"
        log = dict(step=t, frm=cur if cur == "sk" else grid[cur], to=best if best == "sk" else grid[best])
        if best != refc and val(best) < val(refc):
            imp, se = ev.accept(refc, best, scheme)
            ok = imp > (se if accept == "se" else 0.0)
            log.update(drop=val(refc) - val(best), check=imp, se=se, accept=bool(ok))
            if ok:
                cur = best
                start = start if best == "sk" else best
        path.append(log)
        scores[t] = ev.held(cur)
        if t in fresh:                                   # the new snapshot at the inherited θ and family state
            fr = fresh[t]
            if default == "own":                         # θ is not carried: the new average starts from polon's own
                cur = "sk"                               # pair; the search still starts from the last accepted θ
            scores[t] = fr["sk"]["x45"] if cur == "sk" else fr["curves"]["x45"][cur]
    return scores, path, (0.0 if cur == "sk" else grid[cur])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", required=True)
    ap.add_argument("--pieces", required=True)
    ap.add_argument("--ref", default="results/dmm_dirs")
    ap.add_argument("--sides", default=",".join(SIDES))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rules = [dict(scheme=s, search=q, ref=r, accept=c) for s, q, r, c in
             itertools.product(("thirds", "halves"), ("local", "global"), ("refit", "deployed"), ("gt0", "se"))]
    rules.append(dict(scheme="thirds", search="local", ref="deployed", accept="gt0", default="own"))
    out = []
    for side, seed in itertools.product(a.sides.split(","), [int(x) for x in a.seeds.split(",")]):
        fj = os.path.join(a.diag, f"{side}_s{seed}.json")
        if not os.path.exists(fj):
            continue
        dj = json.load(open(fj))
        pcs = torch.load(os.path.join(a.pieces, f"{side}_s{seed}.pt"), weights_only=False)
        grid = dj["grid"]
        events = [Event(r, pcs[f"{r['snapshot']}_{r['step']}"]) for r in dj["records"] if r["tag"] != "fresh"]
        fresh = {r["step"]: r for r in dj["records"] if r["tag"] == "fresh"}
        stored = {r["step"]: r for r in json.load(open(os.path.join(a.ref, f"{side}_s{seed}.json")))["rows"]}
        row = dict(side=side, seed=seed, d=dj["d"], rules=[], events=[],
                   polon={t: fresh[t]["polon"]["45"] if t in fresh else next(e.rec["polon"]["45"] for e in events if e.rec["step"] == t)
                          for t in (128, 200, 250, 300)},
                   stored={t: {k: stored[t]["J"].get(k) for k in ("polon", "fam_fwd", "d1_fwd", "d1_keep_fwd", "d1_nm")} for t in stored},
                   stored_theta_nm={t: stored[t]["theta"].get("d1_nm") for t in stored})
        i0 = grid.index(0.0)
        for ev in events:                               # the forward curve, its noise, and the held-out curves
            e = dict(snapshot=ev.rec["snapshot"], step=ev.rec["step"], n_upd=ev.rec["n_upd"], curve=[])
            for gi, th in enumerate(grid):
                if ev.choose(gi, "thirds") is None:
                    continue
                imp, se = ev.accept(i0, gi, "thirds") if gi != i0 else (0.0, 0.0)
                e["curve"].append(dict(theta=th, jhat_choice=ev.choose(gi, "thirds")[0] - ev.choose(i0, "thirds")[0],
                                       jhat_accept=-imp, se=se, x45=ev.held(gi) - ev.held(i0),
                                       xwin45=None if ev.held(gi, "xwin45") is None else ev.held(gi, "xwin45") - ev.held(i0, "xwin45"),
                                       x34=ev.held(gi, "x34") - ev.held(i0, "x34"), x35=ev.held(gi, "x35") - ev.held(i0, "x35")))
            imp, se = ev.accept("sk", i0, "thirds")
            e["refit0_vs_sk"] = dict(jhat_choice=ev.choose(i0, "thirds")[0] - ev.choose("sk", "thirds")[0], jhat_accept=-imp, se=se,
                                     x45=ev.held(i0) - ev.held("sk"))
            row["events"].append(e)
        for ru in rules:
            sc, path, th = run_rule(events, fresh, grid, **ru)
            row["rules"].append(dict(ru, scores=sc, path=path, theta=th))
        out.append(row)
        print(f"## {side} seed {seed}  polon " + " ".join(f"{row['polon'][t]:.4f}" for t in (128, 200, 250, 300)))
        for k in ("fam_fwd", "d1_fwd", "d1_nm"):
            print(f"  stored {k:34s} " + " ".join("     -" if row["stored"][t][k] is None else f"{row['stored'][t][k]:.4f}" for t in (128, 200, 250, 300))
                  + (f"   θ {[None if v is None else round(v[0], 2) for v in row['stored_theta_nm'].values()]}" if k == "d1_nm" else ""))
        for ru in row["rules"]:
            nm = f"{ru['scheme']}/{ru['search']}/{ru['ref']}/{ru['accept']}" + ("/own" if ru.get("default") == "own" else "")
            print(f"  {nm:41s} " + " ".join(f"{ru['scores'][t]:.4f}" for t in (128, 200, 250, 300))
                  + "   " + " ".join(f"{p['step']}:{p['frm']}>{p['to']}" + ("" if "accept" not in p else f"[{p['check']:+.4f}±{p['se']:.4f}{'✓' if p['accept'] else '✗'}]") for p in ru["path"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("DMM_DIRS_RULE_OK", len(out))


if __name__ == "__main__":
    main()
