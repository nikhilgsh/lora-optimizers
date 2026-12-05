import torch, time
for dt in (torch.float32, torch.float64):
    A = torch.randn(8192, 8192, device="cuda", dtype=dt); A = A @ A.T
    torch.linalg.eigh(A); torch.cuda.synchronize()
    t = time.time(); torch.linalg.eigh(A); torch.cuda.synchronize(); print(dt, "eigh 8192", time.time() - t, flush=True)
