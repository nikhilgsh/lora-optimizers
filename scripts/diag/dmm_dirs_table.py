"""Six-side table of scripts/diag/dmm_dirs.py pipelines from a directory of its JSON outputs: J× at the scoring steps
for polon, fam_fwd, d1_fwd, d1_nm, d1_nm_dep, and the worst case of d1_nm_dep against polon and against d1_nm.

    python scripts/diag/dmm_dirs_table.py results/dmm_dirs_diag/pipeline
"""
import glob
import json
import os
import sys

COLS = ("polon", "fam_fwd", "d1_fwd", "d1_nm", "d1_nm_dep")


def main():
    files = sorted(glob.glob(os.path.join(sys.argv[1], "*_s[0-9].json")))
    worst_p, worst_n, n = (-1.0, None), (-1.0, None), 0
    for fj in files:
        d = json.load(open(fj))
        ev = [e for e in d["events"] if e["pipe"] == "d1_nm_dep" and "check" in e]
        print(f"## {d['side']} d={d['d']} seed={d['seed']}")
        print(" step  " + " ".join(f"{c:>9s}" for c in COLS) + "   θ_nm θ_dep  dep-polon dep-nm")
        for r in d["rows"]:
            J = r["J"]
            dp, dn = J["d1_nm_dep"] - J["polon"], J["d1_nm_dep"] - J["d1_nm"]
            n += 1
            worst_p = max(worst_p, (dp, f"{d['side']} s{d['seed']} step {r['step']}"))
            worst_n = max(worst_n, (dn, f"{d['side']} s{d['seed']} step {r['step']}"))
            print(f" {r['step']:4d}{'f' if r['fresh'] else ' '} " + " ".join(f"{J[c]:9.4f}" for c in COLS)
                  + f"  {r['theta']['d1_nm'][0]:+.2f} {r['theta']['d1_nm_dep'][0]:+.2f}    {dp:+.4f} {dn:+.4f}")
        print("   events: " + "; ".join(f"{e['step']}: to {e['to'] if e['to'] == 'own' else round(e['to'], 2)} drop {e['drop']:+.4f} "
                                        f"check {e['check']:+.4f} {'accept' if e['accept'] else 'keep'}" for e in ev))
    print(f"WORST d1_nm_dep - polon: {worst_p[0]:+.4f} ({worst_p[1]});  d1_nm_dep - d1_nm: {worst_n[0]:+.4f} ({worst_n[1]});  "
          f"{len(files)} runs, {n} cells")


if __name__ == "__main__":
    main()
