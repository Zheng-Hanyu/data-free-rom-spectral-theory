"""Core figure: effective rank and potential energy against the nominal dimension, for the
original isometry target and for dimension-normalised isometry (DNI)."""

import collections
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPACES = [("rank_d", "original", "#c69557"), ("jobs_e9", "DNI  $\\sigma\\propto 1/d$", "#289b85")]
SYSTEMS = [("bistable", "bistable bar"), ("cantilever", "cantilever beam")]


def load():
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for space, _, _ in SPACES:
        for run in glob.glob(os.path.join("runs", space, "*")):
            p = os.path.join(run, "config.json")
            if not os.path.exists(p):
                continue
            cfg = json.load(open(p))
            f = cfg.get("final") or {}
            k = (space, cfg["system"], cfg["latent_dim"])
            for m in ("eff_rank", "energy", "stretch_median"):
                if f.get(m) is not None:
                    agg[k][m].append(f[m])
    return agg


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "figures"
    os.makedirs(out, exist_ok=True)
    agg = load()

    fig, axes = plt.subplots(2, len(SYSTEMS), figsize=(5.2 * len(SYSTEMS), 7.4),
                             sharex=True)
    for j, (sysname, title) in enumerate(SYSTEMS):
        for space, label, color in SPACES:
            ds = sorted({d for (sp, s, d) in agg if sp == space and s == sysname})
            if not ds:
                continue
            for i, (metric, ylab) in enumerate((("eff_rank", "effective rank of $G=J^\\top MJ$"),
                                                ("energy", "mean potential energy"))):
                mu = [np.mean(agg[(space, sysname, d)][metric]) for d in ds]
                sd = [np.std(agg[(space, sysname, d)][metric]) for d in ds]
                axes[i, j].errorbar(ds, mu, yerr=sd, marker="o", capsize=3, color=color,
                                    label=label)
                axes[i, j].set_ylabel(ylab)
                axes[i, j].grid(alpha=0.3)
        axes[0, j].set_title(title)
        axes[1, j].set_xlabel("nominal latent dimension $d$")
        axes[1, j].set_xscale("log", base=2)
        axes[0, j].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e1_e9_comparison.png"), dpi=170)
    print("wrote", os.path.join(out, "e1_e9_comparison.png"))

    # A wide, short variant for the three-page report: one row, four panels.
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.1))
    panels = [(sysname, "eff_rank", "effective rank")
              for sysname, _ in SYSTEMS] + \
             [(sysname, "energy", "mean potential energy") for sysname, _ in SYSTEMS]
    for ax, (sysname, metric, ylab) in zip(axes, panels):
        for space, label, color in SPACES:
            ds = sorted({d for (sp, s_, d) in agg if sp == space and s_ == sysname})
            if not ds:
                continue
            mu = [np.mean(agg[(space, sysname, d)][metric]) for d in ds]
            sd = [np.std(agg[(space, sysname, d)][metric]) for d in ds]
            ax.errorbar(ds, mu, yerr=sd, marker="o", capsize=3, color=color, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16, 32])
        ax.set_xticklabels(["2", "4", "8", "16", "32"])
        ax.minorticks_off()
        ax.set_xlabel("nominal dimension $d$")
        ax.set_ylabel(ylab)
        ax.set_title(dict(SYSTEMS)[sysname], fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "headline.png"), dpi=170)
    print("wrote", os.path.join(out, "headline.png"))


if __name__ == "__main__":
    main()
