"""Run the paired FineWeb sweep with the fixed BPE tokenizer."""
import argparse
import json

from train import ROOT, main as train

METHODS = {"ns5": ["ns"], "pe3": ["pe", "--filter-steps", "3"], "pe5": ["pe"],
           **{f"tikh_{v}": ["tikh-exact", "--tikh-lambda", v]
              for v in ("0", "1e-8", "1e-6", "1e-4", "1e-2")}, "adam": ["adam"]}
BEST_LR = {"ns5": 0.005, "pe3": 0.005, "pe5": 0.005, "tikh_0": 0.005,
           "tikh_1e-8": 0.005, "tikh_1e-4": 0.005, "tikh_1e-2": 0.01}
RATES = [0.002, 0.005, 0.01, 0.02]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[24, 25, 26])
    parser.add_argument("--precision", choices=["float32", "bf16-mixed"], default="float32")
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--steps", type=int, default=10000)
    lr_options = parser.add_mutually_exclusive_group()
    lr_options.add_argument("--lrs", nargs="+", type=float, default=RATES, help="Muon learning rates to sweep")
    lr_options.add_argument("--best-lr", action="store_true", help="Use the LR selected at batch 24 and 6000 steps")
    args = parser.parse_args()
    if args.best_lr and any(m != "adam" and m not in BEST_LR for m in args.methods):
        parser.error("No selected LR for tikh_1e-6 in the batch-24 sweep")
    if min(args.batch, args.steps) < 1:
        parser.error("batch and steps must be positive")
    captures = sorted({max(1, round(step * args.steps / 10000))
                       for step in (1, 10, 100, 500, 1000, 2500, 5000, 7500, 10000)})
    for seed in args.seeds:
        paired = None
        for method in args.methods:
            rates = [None] if method == "adam" else args.lrs
            if args.best_lr and method != "adam":
                rates = [BEST_LR[method]]
            for lr in rates:
                label = method if lr is None else f"{method}_lr{lr}"
                if (args.batch, args.steps) != (12, 10000):
                    label += f"_b{args.batch}_s{args.steps}"
                if args.precision != "float32":
                    label += f"_{args.precision}"
                out = ROOT / "results" / label / f"seed{seed}"
                result = out / "results.json"
                if not result.exists():
                    options = [] if lr is None else ["--muon-lr", str(lr)]
                    train(["--precision", args.precision, "--device", args.device, "--method", *METHODS[method], *options, "--seed", str(seed),
                           "--batch", str(args.batch), "--steps", str(args.steps),
                           "--capture", *map(str, captures), "--out", str(out), "--spectra", "--bpe", str(ROOT / "tokenizer.json"),
                           "--revision", "9bb295ddab0e05d785b879661af7260fed5140fc"])
                row = json.loads(result.read_text())
                if row["device"] != args.device:
                    raise ValueError(f"{out} contains a run on {row['device']}, requested {args.device}")
                hashes = row["train_sha256"], row["validation_sha256"]
                if paired and hashes != paired:
                    raise ValueError(f"Data mismatch at {out}")
                paired = hashes


if __name__ == "__main__":
    main()
