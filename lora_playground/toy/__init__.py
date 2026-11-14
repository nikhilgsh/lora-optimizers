"""Toy models for the LoRA step-size studies (docs/notes/sstar_rank_invariance.md, shared_step_size*.md).

linalg      batched polar factor (Newton-Schulz), smax power iteration, eigh with fp64 retry
analysis    vertex of a loss ladder (S*, eta*)
population  linear teacher-student instance: power-law Sigma_x, teacher D*, label noise
linear        batched LoRA trainer on the linear instance (one run = all rates of a ladder at one rank)
toy models (each with main(argv), run as scripts/toy/toy.py <name>):
  nonlinear_h2  one adapted layer with a nonlinear / cross-entropy head (state-dependent curvature), drain and river probes
  deep          depth-D residual net with a LoRA pair per layer (round-robin option)
  noise_h3      linear toy with a choice of gradient-noise model
  frozenA_cpu   fp64 CPU linear toy, frozen A, exact-SVD polar on B
  nn_relu       frozen 2-layer ReLU net, cross-entropy, frozen A
  landscape     quadratic with Kronecker curvature and matched noise, merged step held at S
  experiments/  rank_lr (S_F* vs S_x* across rank and batch)
_nonlinear      shared loss / probe / ladder helpers of nonlinear_h2 and deep
Entry point: scripts/toy/toy.py <name>; --list prints the names."""
