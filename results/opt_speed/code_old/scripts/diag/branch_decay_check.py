"""Diff a run's _cli_args against a reference log (flags the reference has) and list its evals beside the reference's at the same step.
usage: python scripts/diag/branch_decay_check.py <new.out> <reference log_1.out>"""
import json, sys
def events(p):
    out=[]
    for l in open(p):
        if l.startswith('{'):
            try: out.append(json.loads(l))
            except Exception: pass
    return out
new, ref = sys.argv[1], sys.argv[2]
en, er = events(new), events(ref)
cn = [e for e in en if e.get('event')=='config'][0]['_cli_args']
cr = [e for e in er if e.get('event')=='config'][0]['_cli_args']
for k in sorted(set(cn)|set(cr)):
    if k in cr and cn.get(k, '<absent>') != cr[k]:
        print(f"DIFF {k}: new={cn.get(k,'<absent>')!r} ref={cr.get(k,'<absent>')!r}")
for e in en:
    if e.get('event') in ('resume','branch_decay','halt_after_step','checkpoints_cleaned'):
        print(e)
ref_eval={e['step']:e for e in er if e.get('event')=='eval'}
ts={e['step']:e for e in en if e.get('event')=='train_step'}
for e in en:
    if e.get('event')=='eval':
        r=ref_eval.get(e['step'])
        print('eval', e['step'], 'lr', e['lr'], 'loss', round(e['eval_loss'],5), 'ref', None if r is None else round(r['eval_loss'],5),
              'ref_lr', None if r is None else r['lr'])
