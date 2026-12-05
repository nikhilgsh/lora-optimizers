"""Tables from scripts/diag/dmm_replay.py outputs (one JSON per side).

Table "decomp" (rows with an exact block, --exact_steps of the replay), J_T,w against the dense reference:
  J_diag        the diagonal alone (polon's D_t)
  J_P           the sketched polon (realized U, K)
  top@D 1 | z   exact top-k of C at polon's diagonal, complement at 1 (as polon models it) | at its level z = S2/S1 (= L)
  1mm 1 | z     the same after ONE exact MM step of the diagonal
  cvg 1 | z     the same after the last exact MM iteration
  J_M abs|unit  the sketched MM as implemented | with its multiplier's geometric mean held at 1
Table "first" (the MM variant's first updates): z_used = Σq / Σh, z_old / z_new = exact tr(H²) / tr(H) of the sketched
matrix off the probe's (old) basis / off the basis the refresh writes (old coordinates), lvl_P = polon's own leftover
level after its refresh (new coordinates), ovl = ‖U_oldᵀ U_new‖_F² / k.

    python scripts/diag/dmm_replay_summary.py <json> [<json> ...]
"""
import json
import sys


def vidx(o, spec):
    return o["variants"].index(spec)


def main():
    outs = [json.load(open(p)) for p in sys.argv[1:]]
    f = lambda v: "    -" if v is None else f"{v:5.3f}"
    print("decomp: side step | J_diag | J_P | top@D 1 z | 1mm 1 z | cvg 1 z | J_M abs unit")
    for o in outs:
        vp, vm, vu = vidx(o, "rule=none"), vidx(o, "rule=mm"), vidx(o, "rule=mm,level=unit")
        for row in o["refresh"]:
            if "exact" not in row:
                continue
            e = row["exact"]
            print(f"{o['side']:>14} {row['step']:4d}{' ' if row['refresh'] else '*'}| {f(row['J_diag'])} | {f(row['J'][vp])} | "
                  f"{f(e[0]['J1'])} {f(e[0]['L'])} | {f(e[1]['J1'])} {f(e[1]['L'])} | {f(e[-1]['J1'])} {f(e[-1]['L'])} | "
                  f"{f(row['J'][vm])} {f(row['J'][vu])}")
    print("  (* = not a refresh step: the sketched columns use the basis of the last refresh)")
    print("exact MM iteration, L per iteration (it0 = polon's diagonal):")
    for o in outs:
        for row in o["refresh"]:
            if "exact" in row:
                print(f"{o['side']:>14} {row['step']:4d} | " + " ".join(f(e["L"]) for e in row["exact"])
                      + " | z: " + " ".join(f"{e['z']:.2f}" for e in row["exact"]))
    print("first: side step | z_used z_old z_new | lvl_P | ovl | gm_mm")
    for o in outs:
        vp, vm = vidx(o, "rule=none"), vidx(o, "rule=mm")
        g = lambda v, w=8: " " * (w - 1) + "-" if v is None else f"{v:{w}.2f}"
        for row in o["refresh"]:
            if not row["refresh"]:
                continue
            c, cp = row["var"][vm], row["var"][vp]
            print(f"{o['side']:>14} {row['step']:4d} | {g(c.get('z'))} {g(c.get('z_old'))} {g(c.get('z_new'))} | "
                  f"{g(cp.get('lvl'))} | {g(c['ovl'], 6)} | {g(c['gm'])}")


if __name__ == "__main__":
    main()
