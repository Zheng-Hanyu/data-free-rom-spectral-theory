"""Figure for E4: measured effective rank against the mean-field prediction."""

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABEL = {"uniform": "uniform  $\\omega^2=1$", "three_soft": "three soft + five stiff",
         "geometric": "geometric  $\\omega^2=2^i$"}
COLOR = {"uniform": "#6c96bf", "three_soft": "#c69557", "geometric": "#289b85"}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "figures"
    os.makedirs(out, exist_ok=True)
    rows = []
    for f in glob.glob("runs/e4/results_*.json"):
        rows += json.load(open(f))
    if not rows:
        print("no E4 results")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, dec in zip(axes, ("linear", "mlp")):
        for kind in ("uniform", "three_soft", "geometric"):
            for lam, ls in ((0.5, "-"), (8.0, "--")):
                sub = sorted([r for r in rows if r["system"] == kind and r["lam"] == lam
                              and r["decoder"] == dec], key=lambda r: r["sigma"])
                if not sub:
                    continue
                x = [r["sigma"] for r in sub]
                ax.plot(x, [r["eff_rank_pointwise"] for r in sub], ls, marker="o",
                        color=COLOR[kind], label=f"{LABEL[kind]}, $\\lambda$={lam}")
                ax.plot(x, [r["pred_m"] for r in sub], ":", color=COLOR[kind], alpha=0.55)
        ax.set_xscale("log")
        ax.set_xlabel("$\\sigma$  (target isometry scale)")
        ax.set_title(f"{dec} decoder   (dotted = mean-field prediction)")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 8.6)
    axes[0].set_ylabel("effective rank of $G=J^\\top M J$")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e4_effective_rank.png"), dpi=160)
    print("wrote", os.path.join(out, "e4_effective_rank.png"))


if __name__ == "__main__":
    main()
