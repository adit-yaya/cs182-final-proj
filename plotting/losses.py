"""Generate loss curves"""
import json

import matplotlib.pyplot as plt
import numpy as np

from transfer import RESULTS, STYLES


def run_dir(batch, method, seed):
    lr = 0.005 if batch == 24 and method != "tikh_1e-2" else 0.01
    name = f"{method}_lr{lr}_b{batch}_s{144000 // batch}_bf16-mixed"
    folder = RESULTS / name / f"seed{seed}"
    if (folder / "results.json").exists():
        return folder
    sources = ("best_lr", "updated_sweep") if batch == 24 else ("batch_sweep",)
    for source in sources:
        path = RESULTS / source / name / f"seed{seed}"
        if (path / "results.json").exists():
            return path
    raise FileNotFoundError(folder / "results.json")


def band(ax, x, values, method, marker=None):
    label, color, style = STYLES[method]
    mean = values.mean(0)
    sd = values.std(0, ddof=1)
    ax.fill_between(x, mean-sd, mean+sd, color=color, alpha=.15, lw=0)
    ax.plot(x, mean, label=label, color=color, ls=style, marker=marker, ms=4, lw=1.6)
    ax.grid(alpha=.18)


def main():
    plt.rcParams.update({"font.size": 14, "axes.axisbelow": True})
    grid, axes = plt.subplots(3, 2, figsize=(12, 10), sharex="col", sharey="col")
    for i, batch in enumerate((24, 48, 96)):
        tokens = np.arange(25, 144000 // batch + 1) * batch * 512
        train, val = {}, {}
        for method in STYLES:
            if batch == 96 and method == "pe3":
                continue
            runs = [json.loads((run_dir(batch, method, seed) / "results.json").read_text())
                    for seed in (24, 25, 26)]
            train[method] = np.array([np.convolve(r["losses"], np.ones(25)/25, "valid")
                                      for r in runs])
            val[method] = np.array([[v["loss"] for v in r["validation_losses"]] for r in runs])
        for kind, curves, x in (("training", train, tokens), ("validation", val, np.arange(100, 144000 // batch + 1, 100) * batch * 512)):
            fig, ax = plt.subplots(figsize=(8.4, 5.7), layout="constrained")
            for method, values in curves.items():
                band(ax, x/1e6, values, method, "o" if kind == "validation" else None)
            ax.set(title=f"{kind.capitalize()} loss, batch size {batch}",
                   xlabel="Training tokens (millions)", ylabel=f"{kind.capitalize()} loss (nats/token)",
                   xlim=(0, 74))
            ax.legend(loc="upper right", ncol=2, fontsize=12)
            fig.savefig(RESULTS / f"{kind}_loss_b{batch}.png", dpi=220)
            plt.close(fig)

        # Match the token endpoints of the B=96 moving averages.
        shared = (tokens % (96*512) == 0) & (tokens >= 25*96*512)
        for j, (title, window) in enumerate([("early training", tokens <= 12288000),
                                              ("late training", tokens > 61440000)]):
            mask = shared & window
            ax = axes[i, j]
            for method in ("ns5", "pe5", "tikh_0", "tikh_1e-8", "tikh_1e-4"):
                gap = train[method] - train["tikh_0"]
                band(ax, tokens[mask]/1e6, gap[:, mask], method)
            ax.set_title(f"Batch size {batch}, {title}", fontsize=16)
    grid.subplots_adjust(left=.1, right=.985, bottom=.19, top=.95, hspace=.32, wspace=.22)
    grid.supylabel("Loss difference from exact polar (nats/token)", x=.014, y=.57)
    grid.supxlabel("Training tokens (millions)", y=.105)
    grid.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
                ncol=3, frameon=False, fontsize=16)
    grid.savefig(RESULTS / "training_loss_gap_b24_b48_b96.png", dpi=220)


if __name__ == "__main__":
    main()
