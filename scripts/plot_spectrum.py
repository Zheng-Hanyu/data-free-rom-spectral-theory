"""Figure: predicted against measured metric spectra for the three analytic stiffness spectra."""

import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from romkin.physics.analytic import SPECTRA  # noqa: E402
from e4_analytic_spectrum import predict  # noqa: E402

CASES = [("three_soft", 0.5, 1.0), ("geometric", 0.5, 0.1), ("uniform", 0.5, 1.0)]
LABEL = {"uniform": "uniform", "three_soft": "three soft + five stiff",
         "geometric": "geometric"}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "figures"
    os.makedirs(out, exist_ok=True)
    rows = []
    for f in glob.glob("runs/e4/results_*.json"):
        rows += json.load(open(f))

    fig, axes = plt.subplots(1, len(CASES), figsize=(4.2 * len(CASES), 3.8))
    for ax, (kind, lam, sigma) in zip(np.atleast_1d(axes), CASES):
        hit = [r for r in rows if r["system"] == kind and r["lam"] == lam
               and r["sigma"] == sigma and r["decoder"] == "linear"]
        if not hit:
            continue
        r = hit[0]
        meas = np.asarray(r["metric_eigs_sorted"])
        k = np.sort(SPECTRA[kind])[:8]
        (m, a2, _), _ = predict(SPECTRA[kind], 8, sigma, lam)
        equal = np.zeros(8)
        equal[:m] = a2
        idx = np.arange(1, 9)
        ax.plot(idx, np.maximum(meas, 1e-12), "o-", color="#289b85", label="measured (linear)")
        ax.plot(idx, np.maximum(equal, 1e-12), "s--", color="#c69557",
                label=f"equal-scale  $m^*$={m}")
        ax.set_yscale("log")
        ax.set_ylim(1e-9, max(meas.max(), a2) * 5)
        ax.set_xlabel("mode index")
        ax.set_title(f"{LABEL[kind]}   $\\lambda$={lam}, $\\sigma$={sigma}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(idx, k, ":", color="#888", lw=1)
        ax2.set_yscale("log")
        ax2.set_ylabel("stiffness $k_i$", color="#888")
    np.atleast_1d(axes)[0].set_ylabel("metric eigenvalue $g_i$")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e4_spectrum.png"), dpi=160)
    print("wrote", os.path.join(out, "e4_spectrum.png"))


if __name__ == "__main__":
    main()
