"""Transfer curves"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.polar_express import coeffs_list

RESULTS = ROOT / "results"
STYLES = {
    "tikh_0": ("Exact polar", "#244f83", "-"),
    "tikh_1e-8": ("λ = 1e−8", "#29a4ca", "--"),
    "tikh_1e-4": ("λ = 1e−4", "#278447", "--"),
    "tikh_1e-2": ("λ = 1e−2", "#ce4444", "--"),
    "ns5": ("NS5", "#181818", "-"),
    "pe3": ("PE3", "#888888", "-"),
    "pe5": ("PE5", "#793b89", "-"),
}


def response(method, x):
    if method.startswith("tikh_"):
        return x / np.sqrt(x**2 + float(method.split("_")[1]))
    pe = method.startswith("pe")
    coefficients = coeffs_list[:int(method[-1])] if pe else [(3.4445, -4.775, 2.0315)] * 5
    y = x / 1.01 if pe else x
    for i, (a, b, c) in enumerate(coefficients):
        if pe and i < len(coefficients) - 1:
            y = y / 1.01
        y = y * (a + y*y * (b + c*y*y))
    return np.abs(y)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 14, "axes.axisbelow": True})
    fig, ax = plt.subplots(figsize=(9, 5.7), layout="constrained")
    x = np.geomspace(1e-5, 1, 50000)
    for method, (label, color, style) in STYLES.items():
        ax.semilogx(x, response(method, x), color=color, ls=style, label=label, lw=1.7)
    ax.set(title="NS5, PE3, PE5 and Tikhonov-regularized polar maps",
           xlabel="Frobenius-normalized input singular value", ylabel="Output singular value",
           xlim=(1e-5, 1), ylim=(0, 1.96))
    ax.legend(loc="upper left", fontsize=11)
    ax.grid(which="both", alpha=.16)
    fig.savefig(RESULTS / "transfer_curves.png", dpi=220)
