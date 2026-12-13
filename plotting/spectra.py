"""NS5 histograms"""
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator
import numpy as np
import torch

from losses import RESULTS, run_dir

OPS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
SEEDS = (24, 25, 26)


def load():
    data = {}
    for seed in SEEDS:
        path = run_dir(24, "ns5", seed) / "momenta.pt"
        for snap in torch.load(path, map_location="cpu", weights_only=True):
            _, _, block, group, proj, _ = snap["layer"].split(".")
            key = (seed, snap["step"], int(block)+1, f"{group}.{proj}")
            data[key] = (snap["normalized_sv"].numpy(), snap["output_sv"].numpy())
    return data


def histograms(data):
    steps = [1500, 3000, 4500, 6000]
    layers = [1, 3, 6]
    values = [sv for (_, step, layer, _), pair in data.items()
              if (step in steps and layer == 3) or (step == 3000 and layer in layers)
              for sv in pair]
    low = 10**np.floor(np.log10(min(v.min() for v in values)))
    bins = np.geomspace(low, max(1.5, max(v.max() for v in values)), 101)
    figures = []
    ymax = 0
    for facet, rows in (("step", steps), ("layer", layers)):
        fig, axes = plt.subplots(len(rows), 4, figsize=(13, 2.1*len(rows)+1.35),
                                 sharex=True, sharey=True)
        for i, row in enumerate(rows):
            step, layer = (row, 3) if facet == "step" else (3000, row)
            for j, op in enumerate(OPS):
                ax = axes[i, j]
                for k, (label, color) in enumerate([("Before NS5", "#2878ad"), ("After NS5", "#d07022")]):
                    spectra = [data[s, step, layer, op][k] for s in SEEDS]
                    y = np.mean([100*np.histogram(v, bins)[0]/len(v) for v in spectra], axis=0)
                    ymax = max(ymax, y.max())
                    ax.stairs(y, bins, fill=True, color=color, alpha=.16)
                    ax.stairs(y, bins, color=color, lw=1.4, label=label)
                ax.axvline(.8, color="0.45", ls="--", lw=1.3)
                ax.set_xscale("log")
                ax.set_xlim(bins[0], bins[-1])
                ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.grid(axis="y", alpha=.22)
            axes[i, 0].set_ylabel(f"{facet.title()} {row:,}", fontsize=14)
        for ax, name in zip(axes[0], ("Attention QKV", "Attention output", "MLP up", "MLP down")):
            ax.set_title(name, fontsize=15)
        fig.subplots_adjust(left=.092, right=.985, top=.89, bottom=.15, hspace=.2, wspace=.12)
        fixed = "layer 3" if facet == "step" else "step 3,000"
        fig.suptitle(f"NS5 singular values at {fixed}", fontsize=18)
        fig.supxlabel("Singular value (log scale)", y=.072, fontsize=15)
        fig.supylabel("Singular values per bin (%)", x=.01, fontsize=15)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
        figures.append((facet, fig, axes))
    for facet, fig, axes in figures:
        axes[0, 0].set_ylim(0, ymax*1.05)
        fig.savefig(RESULTS / f"ns5_b24_sv_by_{facet}.png", dpi=220, bbox_inches="tight")


def attenuation(data):
    steps = sorted({key[1] for key in data})
    pct = {key: 100*(output < .8).mean() for key, (_, output) in data.items()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")

    def plot(ax, op, blocks, label, color):
        values = np.array([[np.mean([pct[s, t, b, op] for b in blocks]) for t in steps] for s in SEEDS])
        mean = values.mean(0)
        sd = values.std(0, ddof=1)
        ax.fill_between(steps, mean-sd, mean+sd, color=color, alpha=.15, lw=0)
        ax.plot(steps, mean, label=label, color=color, marker="o", ms=4, lw=1.6)

    names = ("Attention QKV", "Attention Output", "MLP Expansion", "MLP Contraction")
    for op, name, color in zip(OPS, names, ("#d95f02", "#7570b3", "#1b9e77", "#66a61e")):
        plot(axes[0], op, range(1, 7), name, color)
    for block, color in enumerate(plt.cm.viridis(np.linspace(.06, .95, 6)), 1):
        plot(axes[1], OPS[1], [block], f"Block {block}", color)
    titles = ("(a) Attenuation by Operator Type", "(b) Attenuation by Block Depth (Attention Output)")
    for ax, title in zip(axes, titles):
        ax.grid(alpha=.18)
        ax.set(title=title, xlabel="Training Step", ylabel="Output Singular Values Below 0.8 (%)",
               xlim=(-70, 6100))
        ax.title.set_fontsize(13)
        ax.legend(loc="upper right", fontsize=9)
    fig.savefig(RESULTS / "ns5_filtering_by_operator_and_depth.png", dpi=220)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 12, "axes.axisbelow": True})
    snapshots = load()
    histograms(snapshots)
    plt.rcParams.update({"font.size": 14})
    attenuation(snapshots)
