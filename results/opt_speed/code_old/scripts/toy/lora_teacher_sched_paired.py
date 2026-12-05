import json, collections, statistics as st
rows=[json.loads(l) for l in open('/mnt/home/nghosh/lora/results/lora_teacher_ce/schedules_runs.jsonl')]
best={}
by=collections.defaultdict(dict)
for r in rows:
    by[(r.get('schedule','linear'),r['opt'],r['B'],r['lr'])][r['seed']]=r['final']
for (s,o,B,lr),d in by.items():
    m=sum(d.values())/3
    if (s,o,B) not in best or m<best[(s,o,B)][0]: best[(s,o,B)]=(m,lr,d)
print("# paired per-seed gaps at each arm's tuned lr (same seed = same init and data stream); seed sd of each arm at its tuned lr")
for B in (16,128):
  for s in ('linear','const_avg','inv_t'):
    out=[]
    for a,b in (('nys','polora'),('nys_fr','polora'),('nys','dimuon'),('polora','dimuon')):
      if (s,a,B) in best and (s,b,B) in best:
        da,db=best[(s,a,B)][2],best[(s,b,B)][2]
        g=[da[k]-db[k] for k in range(3)]
        out.append(f"{a}-{b} [{', '.join(f'{x:+.4f}' for x in g)}]")
    sd="  ".join(f"{o}:{st.stdev(best[(s,o,B)][2].values()):.4f}" for o in ('dimuon','polora','nys','nys_fr') if (s,o,B) in best)
    print(f"B={B:4d} {s:9s} "+"  ".join(out)+"  | sd "+sd)
