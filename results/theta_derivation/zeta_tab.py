import sys, math; sys.path.insert(0, "/tmp/thetaderiv"); import pl, fam
print("leading-order p=1, g(ζ)=1-ζ/2:")
for Z in (0.5, 1, 2, 4, 6.75, 10, 30, 100, 1e3, 1e5):
    print(f"  Z={Z:g} ζ_lo={fam.zeta_lo(Z):.3f}")
print("ζ*(p,Z,X):")
for p in (0.7, 1.0, 1.2, 1.5):
    for Z in (1.35, 4.05, 6.75, 13.5, 135.0):
        print(f"  p={p} Z={Z}: " + "  ".join(f"X={X}:{pl.zeta_star(p, Z, X):.3f}" for X in (1, 2, 4, 10, 100, 1e4)))
