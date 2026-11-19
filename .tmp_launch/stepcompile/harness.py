import sys, argparse, copy, torch
import os; sys.path.insert(0, os.environ.get("TOYDIR", "/mnt/home/nghosh/lora/scripts/toy"))
import lora_teacher_ce as ce
import lora_teacher_ce_batched as tb

def make_cells(opt, C, dev, lr=0.3, B=16, m=32, N=64000):
    ap = argparse.ArgumentParser(); ce.add_args(ap); ap.set_defaults(T_ref=0)
    base = ap.parse_args(["--base_scale", "1", "--delta_scale", "0.3", "--N", str(N)])
    base.beta1 = None
    cells = []
    for j in range(C):
        c = tb.cell_namespace(base, opt=opt, B=B, m=m, lr=lr, seed=j)
        c.T = c.N // c.B
        c.net = ce.Net(c.d_in, c.d_h, c.V, c.r, c.seed).to(dev)
        cells.append(c)
    return cells

def build(opt, C, dev, **kw):
    cells = make_cells(opt, C, dev, **kw)
    insts = [tb.build_instance(cells, s) for s in (0, 1)]
    return cells, insts

def fake_grads(cells, gen, dev):
    for c in cells:
        for p in c.net.parameters():
            if p.requires_grad:
                p.grad = torch.randn(p.shape, generator=gen).to(dev) * 1e-2
