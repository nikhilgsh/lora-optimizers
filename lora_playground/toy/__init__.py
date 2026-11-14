"""Toy models for the LoRA step-size studies (docs/notes/sstar_rank_invariance.md, shared_step_size*.md).

linalg      batched polar factor (Newton-Schulz), smax power iteration, eigh with fp64 retry
analysis    vertex of a loss ladder (S*, eta*)
population  linear teacher-student instance: power-law Sigma_x, teacher D*, label noise
linear      batched LoRA trainer on the linear instance (one run = all rates of a ladder at one rank)
Entry point: scripts/toy/toy.py <experiment>."""
