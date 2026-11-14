"""Single entry point for the toy models (library: lora_playground.toy).

  python scripts/toy/toy.py linear [flags]    linear LoRA toy, rate ladder per rank (lora_playground.toy.linear)
  python scripts/toy/toy.py rank_lr [flags]   S_F* vs S_x* across rank at batch below / above B_simple
                                              (lora_playground.toy.experiments.rank_lr)"""
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__); sys.exit(0)
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd == "linear":
        from lora_playground.toy.linear import main as m
    elif cmd == "rank_lr":
        from lora_playground.toy.experiments.rank_lr import main as m
    else:
        sys.exit(f"unknown experiment {cmd!r}; see --help")
    m(argv)


if __name__ == "__main__":
    main()
