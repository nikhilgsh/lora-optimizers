"""Single entry point for the toy models (library: lora_playground.toy).

  python scripts/toy/toy.py <name> [flags]

<name> is a module of lora_playground.toy (e.g. linear) or of lora_playground.toy.experiments (e.g. rank_lr) that
defines main(argv). `python scripts/toy/toy.py --list` prints the available names."""
import importlib
import pkgutil
import sys

import lora_playground.toy as toy
import lora_playground.toy.experiments as experiments

LIBRARY_ONLY = {"linalg", "analysis", "population", "experiments"}


def names():
    out = {}
    for pkg in (toy, experiments):
        for m in pkgutil.iter_modules(pkg.__path__):
            if m.name not in LIBRARY_ONLY and not m.name.startswith("_"):
                out.setdefault(m.name, f"{pkg.__name__}.{m.name}")
    return out


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__); sys.exit(0)
    avail = names()
    if sys.argv[1] == "--list":
        print("\n".join(sorted(avail))); sys.exit(0)
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd not in avail:
        sys.exit(f"unknown toy {cmd!r}; available: {', '.join(sorted(avail))}")
    mod = importlib.import_module(avail[cmd])
    if not hasattr(mod, "main"):
        sys.exit(f"{avail[cmd]} has no main(argv)")
    mod.main(argv)


if __name__ == "__main__":
    main()
