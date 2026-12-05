import json, glob, sys, numpy as np
for dn in sys.argv[1:]:
    for fj in sorted(glob.glob(dn + '/*.json')):
        d = json.load(open(fj))
        R = d['rows']
        dp = np.array([r['dep'] - r['polon'] for r in R]); dj = np.array([r['dep'] - r['j_star'] for r in R])
        df = np.array([r['dep'] - r['fam'] for r in R]); r0 = np.array([r['j_refit0'] - r['polon'] for r in R])
        th = [r['theta'] for r in R]; ts = [r['theta_star'] for r in R]
        acc = sum(e['accept'] for e in d['events'])
        print(f"{d['side']:14s} every {d['every']:3d} s{d['seed']} n={len(R):2d} dep-polon mean {dp.mean():+.4f} max {dp.max():+.4f} (step {R[int(dp.argmax())]['step']}) | dep-fam mean {df.mean():+.4f} max {df.max():+.4f} | "
              f"dep-J* mean {dj.mean():+.4f} max {dj.max():+.4f} | refit0-polon mean {r0.mean():+.4f} | θ {min(th):+.2f}..{max(th):+.2f} adopted {sum(r['adopted'] for r in R)}/{len(R)} θ* {min(ts):+.1f}..{max(ts):+.1f} | accepts {acc}/{len(d['events'])}"
              + (f" | θ_age-matched {[r.get('theta_age_matched') for r in R]}" if any('age_matched' in r for r in R) else ''))
