"""Final aggregation: the ablation tables and Pareto curves the report needs.

Covers the alpha ablation, the C = sigma0 * d0 sensitivity, the lambda(d) control against
DNI, and the accuracy/speed comparison against the linear-modal baseline.
"""

import collections
import glob
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BRANCH = "runs/bistable_branches_all.json"


def _branch_lookup():
    """Run name -> (rel_up, rel_down), from the combined branch-projection file."""
    if not os.path.exists(BRANCH):
        return {}
    try:
        data = json.load(open(BRANCH))
    except Exception:
        return {}
    return {k: (v.get("rel_up"), v.get("rel_down")) for k, v in data.items()}


def load_runs(pattern):
    BRANCHES = _branch_lookup()
    out = []
    for run in sorted(glob.glob(pattern)):
        cfg_p = os.path.join(run, "config.json")
        if not os.path.exists(cfg_p):
            continue
        cfg = json.load(open(cfg_p))
        final = cfg.get("final") or {}
        name = os.path.basename(run)
        # the sweep passes --sigma-dnorm / --sigma-dnorm-alpha on the command line only, so
        # they are not in config.json; recover them from the run directory name
        m_dn = re.search(r"sigma_dnorm([0-9.]+)", name)
        m_al = re.search(r"sigma_dnorm_alpha([0-9.]+)", name)
        row = {"run": name, "system": cfg.get("system"),
               "d": cfg.get("latent_dim"), "seed": cfg.get("seed"),
               "lam": cfg.get("lam"), "sigma": cfg.get("sigma"),
               "sigma_dnorm": cfg.get("sigma_dnorm") or (float(m_dn.group(1)) if m_dn else 0),
               "sigma_dnorm_alpha": cfg.get("sigma_dnorm_alpha")
               or (float(m_al.group(1)) if m_al else 1.0),
               "lam_dnorm": cfg.get("lam_dnorm") or (1 if "lamdnorm" in name else 0),
               "eff_rank": final.get("eff_rank"), "energy": final.get("energy"),
               "stretch": final.get("stretch_median"),
               "trace": final.get("metric_trace")}
        ev_p = os.path.join(run, "eval.json")
        if os.path.exists(ev_p):
            try:
                ev = json.load(open(ev_p))
            except Exception:
                ev = {}
            for k in ("proj_rel", "proj_rel_median", "proj_rel_p95",
                      "traj_mass_rms", "modal_capture",
                      "step_time_full", "step_time_reduced"):
                row[k] = ev.get(k)
        br = BRANCHES.get(row["run"])
        if br is None:
            br_p = os.path.join(run, "branches.json")
            if os.path.exists(br_p):
                try:
                    j = json.load(open(br_p))
                    br = (j.get("rel_up"), j.get("rel_down"))
                except Exception:
                    br = None
        if br is not None:
            row["branch_up"], row["branch_down"] = br
        out.append(row)
    return out


def agg(rows, keys, metrics):
    g = collections.defaultdict(list)
    for r in rows:
        g[tuple(r.get(k) for k in keys)].append(r)
    out = {}
    for k, v in g.items():
        out[k] = {}
        for m in metrics:
            x = [r[m] for r in v if r.get(m) is not None]
            out[k][m] = (float(np.mean(x)), float(np.std(x)), len(x)) if x else None
    return out


def fmt(v, p=3):
    if v is None:
        return "—"
    return f"{v[0]:.{p}f}±{v[1]:.{p}f}" if v[2] > 1 else f"{v[0]:.{p}f}"


def pareto_C(out_dir):
    """Effective rank, energy and branch projection error against C = sigma0 * d0."""
    rows = [r for r in load_runs("runs/jobs_e9/*") + load_runs("runs/jobs_Csens/*")
            + load_runs("runs/rank_d/*")
            if r["system"] == "bistable" and r["d"] == 32]
    if not rows:
        return
    for r in rows:
        # sigma(d) = C/d, so C = sigma * d; using the stored sigma avoids depending on
        # whether the run recorded the dnorm arguments
        r["C"] = round(r["sigma"] * r["d"], 6)
    a = {k[0]: v for k, v in agg(rows, ["C"],
                                 ["eff_rank", "energy", "branch_up", "branch_down",
                                  "proj_rel_median", "traj_mass_rms"]).items()}
    Cs = sorted(a)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.3))
    panels = (("eff_rank", "effective rank"),
              ("energy", "mean potential energy"),
              ("branch_up", "buckled-up projection error"),
              ("proj_rel_median", "median projection error"))
    for ax, (m, lab) in zip(axes, panels):
        xs = [c for c in Cs if a[c].get(m)]
        mu = [a[c][m][0] for c in xs]
        sd = [a[c][m][1] for c in xs]
        ax.errorbar(xs, mu, yerr=sd, marker="o", capsize=3, color="#289b85")
        ax.set_xscale("log")
        ax.set_xticks(Cs)
        ax.set_xticklabels([f"{c:g}" for c in Cs], fontsize=7)
        ax.minorticks_off()
        ax.set_xlabel("$C=\\sigma_0 d_0$")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pareto_C.png"), dpi=170)
    print("wrote pareto_C.png")
    with open(os.path.join(out_dir, "..", "results", "pareto_C.md"), "w") as fh:
        fh.write("| C | 有效秩 | 势能 | 上支投影误差 | 下支投影误差 | 投影误差(中位) | 轨迹误差 |\n")
        fh.write("|---|---|---|---|---|---|---|\n")
        for c in Cs:
            v = a[c]
            fh.write(f"| {c:.4g} | {fmt(v['eff_rank'],2)} | {fmt(v['energy'])} | "
                     f"{fmt(v['branch_up'])} | {fmt(v['branch_down'])} | "
                     f"{fmt(v['proj_rel_median'])} | {fmt(v['traj_mass_rms'])} |\n")


def alpha_ablation(out_dir):
    rows = []
    for r in load_runs("runs/rank_d/*"):
        if not r["sigma_dnorm"]:
            r["alpha"] = 0.0
            rows.append(r)
    for r in load_runs("runs/jobs_alpha/*") + load_runs("runs/jobs_e9/*"):
        r["alpha"] = r["sigma_dnorm_alpha"] if r["sigma_dnorm"] else 0.0
        rows.append(r)
    if not rows:
        return
    a = agg(rows, ["system", "d", "alpha"],
            ["eff_rank", "energy", "stretch", "proj_rel_median", "branch_up"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, m, lab in zip(axes, ("eff_rank", "energy", "branch_up"),
                          ("effective rank", "mean potential energy",
                           "buckled-up projection error")):
        for key, colour in (("bistable", "#c69557"), ("cantilever", "#289b85")):
            ks = sorted(k for k in a if k[0] == key and a[k].get(m))
            if not ks:
                continue
            ax.errorbar([k[2] for k in ks], [a[k][m][0] for k in ks],
                        yerr=[a[k][m][1] for k in ks], marker="o", capsize=3,
                        color=colour, label=key)
        ax.set_xlabel(r"$\alpha$  in  $\sigma(d)=\sigma_0(d_0/d)^\alpha$")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "alpha_ablation.png"), dpi=170)
    print("wrote alpha_ablation.png")
    with open(os.path.join(out_dir, "..", "results", "alpha_table.md"), "w") as fh:
        fh.write("### alpha 消融（1e6 步，3 种子，"
                 "$\\sigma(d)=\\sigma_0(d_0/d)^\\alpha$，$d_0=4$；"
                 "alpha=0 为原始设置）\n\n")
        fh.write("| 系统 | d | alpha | 有效秩 | 势能 | stretch | 投影误差(中位) | "
                 "上支误差 |\n|---|---|---|---|---|---|---|---|\n")
        for k in sorted(a):
            v = a[k]
            fh.write(f"| {k[0]} | {k[1]} | {k[2]} | {fmt(v['eff_rank'],2)} | "
                     f"{fmt(v['energy'])} | {fmt(v['stretch'])} | "
                     f"{fmt(v.get('proj_rel_median'))} | {fmt(v['branch_up'])} |\n")


def lam_vs_dni(out_dir):
    rows = []
    for space, variant in (("rank_d", "original"), ("jobs_e9", "DNI"),
                           ("jobs_lamdnorm", "lambda(d)")):
        for r in load_runs(f"runs/{space}/*"):
            if r["system"] != "bistable":
                continue
            r["variant"] = variant
            rows.append(r)
    if not rows:
        return
    a = agg(rows, ["variant", "d"], ["eff_rank", "energy", "trace",
                                  "proj_rel_median", "traj_mass_rms"])
    with open(os.path.join(out_dir, "..", "results", "lam_vs_dni.md"), "w") as fh:
        fh.write("| 变体 | d | 有效秩 | 势能 | tr(G) | 投影误差(中位) | "
                 "轨迹误差 |\n|---|---|---|---|---|---|---|\n")
        for k in sorted(a, key=lambda x: (x[0], x[1])):
            v = a[k]
            fh.write(f"| {k[0]} | {k[1]} | {fmt(v['eff_rank'],2)} | {fmt(v['energy'])} | "
                     f"{fmt(v['trace'],4)} | {fmt(v['proj_rel_median'])} | "
                     f"{fmt(v['traj_mass_rms'])} |\n")
    print("wrote results/lam_vs_dni.md")


def supplementary():
    """Assemble every table into one supplementary document."""
    parts = ["# 补充材料：全部实验结果", "",
             "本文件由 `scripts/final_tables.py` 自动生成，数字全部来自 `runs/` 下的真实实验。", ""]
    for name, title in (("pareto_C.md", "C = sigma0*d0 敏感性（双稳态，d=32）"),
                        ("alpha_table.md", "alpha 消融"),
                        ("lam_vs_dni.md", "lambda(d) 对照与 DNI"),
                        ("e1_table.md", "E1：有效秩随名义维度"),
                        ("e2_table.md", "E2：lambda 扫描"),
                        ("e3_table.md", "E3：sigma 扫描"),
                        ("benchmark_table.md", "仿真基准"),
                        ("e4_table.md", "E4：解析刚度谱")):
        path = os.path.join("results", name)
        if os.path.exists(path):
            parts += [f"## {title}", "", open(path).read(), ""]
    with open(os.path.join("results", "supplementary.md"), "w") as fh:
        fh.write("\n".join(parts))
    print("wrote results/supplementary.md")


def extra_tables():
    """E1/E2/E3/E4 tables for the supplementary material."""
    os.makedirs("results", exist_ok=True)
    specs = [("rank_d", "d", "E1：有效秩随名义维度（1e6 步，3 种子）", "e1_table.md"),
             ("lambda", "lam", "E2：lambda 扫描（d=8）", "e2_table.md"),
             ("sigma", "sigma", "E3：sigma 扫描（d=8）", "e3_table.md")]
    for space, key, title, fname in specs:
        rows = load_runs(f"runs/{space}/*")
        if not rows:
            continue
        a = agg(rows, ["system", key], ["eff_rank", "energy", "stretch", "trace",
                                        "proj_rel_median", "traj_mass_rms", "modal_capture"])
        with open(os.path.join("results", fname), "w") as fh:
            fh.write(f"### {title}\n\n")
            fh.write(f"| 系统 | {key} | 有效秩 | 势能 | stretch | tr(G) | 投影误差(中位) | "
                     f"轨迹误差 | 模态重合度 |\n|---|---|---|---|---|---|---|---|---|\n")
            for k in sorted(a, key=lambda x: (str(x[0]),
                                              x[1] if isinstance(x[1], (int, float)) else 0)):
                v = a[k]
                fh.write(f"| {k[0]} | {k[1]} | {fmt(v['eff_rank'],2)} | {fmt(v['energy'])} | "
                         f"{fmt(v['stretch'])} | {fmt(v['trace'],4)} | "
                         f"{fmt(v.get('proj_rel_median'))} | {fmt(v['traj_mass_rms'])} | "
                         f"{fmt(v['modal_capture'])} |\n")
        print("wrote results/" + fname)


def e4_table():
    """Analytic-spectrum verification: soft-mode alignment and the equal-scale prediction."""
    rows = []
    for f in sorted(glob.glob("runs/e4/results_*of6.json")):
        rows += json.load(open(f))
    if not rows:
        return
    with open(os.path.join("results", "e4_table.md"), "w") as fh:
        fh.write("### E4：解析刚度谱（线性 decoder + 二次势能，理论可精确求解）\n\n")
        fh.write("`m*` 为等尺度近似的活跃模态数，`rank` 为实测的非零特征值个数，"
                 "`min cos` 为 decoder 切空间与最软 m* 个物理模态的最小主角余弦"
                 "（软模态对齐定理要求为 1）。完整谱模型的逐特征值对比见 "
                 "`docs/theory_verification.md`。\n\n")
        fh.write("| 谱 | d | lambda | sigma | decoder | m* | rank | min cos | "
                 "pred a^2 | meas a^2 | 有效秩 | 势能 | stretch |\n"
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in sorted(rows, key=lambda r: (r["system"], r["d"], r["lam"], r["sigma"],
                                             r["decoder"], r["seed"])):
            eigs = np.asarray(r.get("metric_eigs_sorted", []), dtype=float)
            m = int(r.get("pred_m", 0))
            meas = float(np.mean(eigs[:m])) if m and len(eigs) >= m else float("nan")
            fh.write(f"| {r['system']} | {r['d']} | {r['lam']} | {r['sigma']} | "
                     f"{r['decoder']} | {m} | {r.get('numeric_rank', 0)} | "
                     f"{r.get('modal_cos_min', float('nan')):.6f} | "
                     f"{r.get('pred_a2', float('nan')):.4g} | {meas:.4g} | "
                     f"{r.get('eff_rank_of_mean', float('nan')):.2f} | "
                     f"{r.get('energy', float('nan')):.4f} | "
                     f"{r.get('stretch', float('nan')):.3f} |\n")
    print("wrote results/e4_table.md")


def benchmark_table():
    """Timing benchmark, from runs/benchmark.json."""
    path = os.path.join("runs", "benchmark.json")
    if not os.path.exists(path):
        return
    data = json.load(open(path))
    with open(os.path.join("results", "benchmark_table.md"), "w") as fh:
        fh.write("### 仿真基准（同一外力序列，60 步，预热后稳态中位数）\n\n")
        fh.write("| 运行 | 系统 | d | DNI | 全阶 ms | 降阶 ms | 加速 | 全阶迭代 | "
                 "降阶迭代 | 轨迹误差 |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for name in sorted(data):
            v = data[name]
            fh.write(f"| {name} | {v.get('system')} | {v.get('d')} | "
                     f"{'是' if 'sigma_dnorm' in name else '否'} | "
                     f"{v.get('full_ms_median', float('nan')):.2f} | "
                     f"{v.get('reduced_ms_median', float('nan')):.2f} | "
                     f"{v.get('speedup', float('nan')):.2f}x | "
                     f"{v.get('full_iters', float('nan')):.1f} | "
                     f"{v.get('reduced_iters', float('nan')):.1f} | "
                     f"{v.get('traj_mass_rms', float('nan')):.4f} |\n")
    print("wrote results/benchmark_table.md")


def main():
    out_dir = "figures"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    pareto_C(out_dir)
    alpha_ablation(out_dir)
    lam_vs_dni(out_dir)
    extra_tables()
    benchmark_table()
    e4_table()
    supplementary()


if __name__ == "__main__":
    main()
