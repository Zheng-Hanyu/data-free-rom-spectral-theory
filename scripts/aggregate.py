"""Aggregate experiment results into tables and figures."""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METRICS = ["eff_rank", "energy", "stretch_median", "inversion", "proj_rel", "proj_abs",
           "traj_mass_rms", "step_time_reduced", "step_time_full", "train_seconds"]


def load_runs(runs_dir):
    rows = []
    for run in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        cfg_path = os.path.join(run, "config.json")
        if not os.path.exists(cfg_path):
            continue
        with open(cfg_path) as fh:
            cfg = json.load(fh)
        row = {"run": os.path.basename(run), "system": cfg.get("system"),
               "sampling": cfg.get("sampling", "uniform"),
               "schedule": cfg.get("schedule", "linear"),
               "latent_dim": cfg.get("latent_dim"), "seed": cfg.get("seed"),
               "lam": cfg.get("lam"), "sigma": cfg.get("sigma"),
               "sigma_mult": cfg.get("sigma_mult", 1.0),
               "train_seconds": cfg.get("train_seconds"),
               "shuffle": bool(cfg.get("paas", {}).get("shuffle_scores", False))}
        method = {"linear": "original", "fixed": "fixed", "adaptive": "fae"}[row["schedule"]]
        if row["sampling"] == "paas":
            method = "paas_shuffle" if row["shuffle"] else (
                "combined" if row["schedule"] == "adaptive" else "paas")
        row["method"] = method
        for key in ("energy", "stretch_median", "inversion", "eff_rank", "metric_trace"):
            final = cfg.get("final") or {}
            if key in final:
                row[key] = final[key]
        eval_path = os.path.join(run, "eval.json")
        if os.path.exists(eval_path):
            with open(eval_path) as fh:
                ev = json.load(fh)
            for key in ("proj_rel", "proj_abs", "traj_mass_rms", "traj_pos_rms",
                        "step_time_reduced", "step_time_full", "effective_rank",
                        "effective_rank_norm", "metric_cond"):
                if key in ev:
                    row[key] = ev[key]
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    keys = ["system", "method", "latent_dim"]
    present = [m for m in METRICS if m in df.columns]
    agg = df.groupby(keys)[present].agg(["mean", "std", "count"])
    agg.to_csv(os.path.join(out_dir, "summary.csv"))
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write(agg.to_markdown())
    return agg


def plot_bars(df, metric, out_path, title=None):
    if metric not in df.columns:
        return
    fig, axes = plt.subplots(1, df["system"].nunique(), figsize=(5 * df["system"].nunique(), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (system, sub) in zip(axes, df.groupby("system")):
        order = [m for m in ["original", "fixed", "fae", "paas", "paas_shuffle", "combined"]
                 if m in set(sub["method"])]
        means = [sub[sub["method"] == m][metric].mean() for m in order]
        stds = [sub[sub["method"] == m][metric].std() for m in order]
        ax.bar(order, means, yerr=stds, capsize=3, color=["#888", "#6c96bf", "#289b85",
                                                           "#c69557", "#b0b0b0", "#a18dbb"][:len(order)])
        ax.set_title(f"{system}  {metric}")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_curves(runs_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        csv_path = os.path.join(run, "train.csv")
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        name = os.path.basename(run)
        axes[0].plot(df["step"], df["energy"], lw=1, alpha=0.8, label=name)
        if "eff_rank" in df.columns:
            axes[1].plot(df["step"], df["eff_rank"], lw=1, alpha=0.8, label=name)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("E_pot")
    axes[0].set_yscale("log")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("effective rank")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "curves.png"), dpi=150)
    plt.close(fig)


def plot_sweep(df, xkey, metric, out_path, logx=False):
    """Line plot of a metric against one swept hyper-parameter, one line per method."""
    if metric not in df.columns or xkey not in df.columns:
        return
    fig, axes = plt.subplots(1, df["system"].nunique(), figsize=(5 * df["system"].nunique(), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (system, sub) in zip(axes, df.groupby("system")):
        for method, msub in sub.groupby("method"):
            g = msub.groupby(xkey)[metric].agg(["mean", "std", "count"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0.0), marker="o",
                        capsize=3, label=method)
        ax.set_xlabel(xkey)
        ax.set_ylabel(metric)
        ax.set_title(system)
        if logx:
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_tradeoff(df, out_path):
    """Energy against effective rank: the trade-off the paper's two hyper-parameters control."""
    if not {"energy", "eff_rank"}.issubset(df.columns):
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for method, sub in df.groupby("method"):
        ax.scatter(sub["eff_rank"], sub["energy"], s=18, alpha=0.75, label=method)
    ax.set_xlabel("effective rank of G = J^T M J")
    ax.set_ylabel("mean potential energy")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/formal")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    df = load_runs(args.runs)
    if df.empty:
        print("no runs found")
        return
    print(df.groupby(["system", "method"]).size())
    summarise(df, args.out)
    for metric in ("eff_rank", "energy", "proj_rel", "traj_mass_rms", "step_time_reduced"):
        plot_bars(df, metric, os.path.join(args.out, f"bar_{metric}.png"))
    for xkey, logx in (("latent_dim", False), ("lam", True), ("sigma", True)):
        if xkey in df.columns:
            plot_sweep(df, xkey, "eff_rank", os.path.join(args.out, f"reff_vs_{xkey}.png"), logx)
            plot_sweep(df, xkey, "energy", os.path.join(args.out, f"energy_vs_{xkey}.png"), logx)
    plot_tradeoff(df, os.path.join(args.out, "tradeoff.png"))
    plot_curves(args.runs, args.out)
    print(f"wrote tables and figures to {args.out}")


if __name__ == "__main__":
    main()
