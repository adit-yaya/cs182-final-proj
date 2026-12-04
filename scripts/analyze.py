"""Summarize completed runs in results/ and plot paired loss trajectories."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "results"


def main():
    runs = sorted(ROOT.glob("*/seed*/results.json"))
    if not runs:
        raise SystemExit("No completed runs found.")
    with (ROOT / "spectra.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "seed", "step", "layer", "median_output_sv",
                         "pct_below_0.2", "pct_below_0.8", "pct_above_1.2"])
        groups = {}
        for path in runs:
            label = path.parents[1].name
            data = json.loads(path.read_text())
            groups.setdefault(label, []).append(data)
            for snap in torch.load(path.with_name("momenta.pt"), map_location="cpu"):
                s = snap["output_sv"]
                writer.writerow([label, data["seed"], snap["step"], snap["layer"],
                                 s.quantile(0.5).item(), *[100 * x.double().mean().item()
                                 for x in (s < 0.2, s < 0.8, s > 1.2)]])
    for kind in ("training", "validation"):
        fig, ax = plt.subplots(figsize=(10, 6))
        for label, rows in groups.items():
            if kind == "training":
                ys = [np.convolve(r["losses"], np.ones(25) / 25, "valid") for r in rows]
                steps = np.arange(25, 25 + len(ys[0]))
            else:
                ys = [[v["loss"] for v in r["validation_losses"]] for r in rows]
                steps = [v["step"] for v in rows[0]["validation_losses"]]
            mean = np.mean(ys, axis=0)
            line, = ax.plot(steps, mean, label=label)
            if len(ys) > 1:
                sd = np.std(ys, axis=0, ddof=1)
                ax.fill_between(steps, mean - sd, mean + sd, color=line.get_color(), alpha=.12)
        ax.set(xlabel="Training step", ylabel=f"{kind.capitalize()} loss")
        ax.legend(fontsize=7, bbox_to_anchor=(1, 1), loc="upper left")
        fig.savefig(ROOT / f"{kind}_loss.png", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
