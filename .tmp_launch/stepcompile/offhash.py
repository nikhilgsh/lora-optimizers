import harness, torch, sys, hashlib, json
import lora_teacher_ce_batched as tb
import lora_playground
dev = sys.argv[1]
out = {"lora_playground": lora_playground.__file__}
for opt in ("polora", "nys", "dimuon"):
    cells, insts = harness.build(opt, 4, dev, N=3200)   # T_ref = 200 -> nys refresh every 5 steps
    for t in range(40):
        harness.fake_grads(cells, torch.Generator().manual_seed(t), dev)
        lrs = [0.3 * (1 - t / 41) * (1 + 0.1 * j) for j in range(4)]
        for o in insts:
            o.param_groups[0]["lr"] = tb.PerCellLR(lrs, dev); o.step()
    h = hashlib.sha256()
    for c in cells:
        for p in c.net.parameters(): h.update(p.detach().cpu().numpy().tobytes())
    out[opt] = h.hexdigest()
print(json.dumps(out))
