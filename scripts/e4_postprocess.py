"""Post-process the E4 runs: principal angles to the softest physical modes, and the
corrected closed-form scale.

The principal-angle check is the direct test of the soft-mode alignment theorem: the decoder
tangent space should be exactly the span of the m softest physical modes, where m is the
number of non-negligible eigenvalues of the pull-back metric.
"""

import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import jax
import jax.numpy as jnp

from romkin.physics.analytic import SPECTRA, spectrum_system  # noqa: E402
from romkin.learning.trainer import load_params  # noqa: E402
from romkin.learning.decoder import decode  # noqa: E402
from e4_analytic_spectrum import predict  # noqa: E402


def principal_cosines(params, system, n_active, d, tol=1e-8):
    """Cosines of the principal angles between the decoder tangent space and the softest modes."""
    J = np.asarray(jax.jacfwd(lambda z: decode(params, z, 1.0))(jnp.zeros(d)))
    G = J.T @ J
    w, V = np.linalg.eigh(G)
    order = np.argsort(w)[::-1]
    active = int(np.sum(w[order] > tol * max(w[order][0], 1e-30)))
    m = min(n_active, active)
    A = J @ V[:, order[:m]]
    Q, _ = np.linalg.qr(A)
    n = J.shape[0]
    soft = np.eye(n)[:, :m]          # K is diagonal, so the modes are the coordinate axes
    cos = np.linalg.svd(Q.T @ soft, compute_uv=False)
    return cos, active, np.sort(w)[::-1]


def main():
    runs = sorted(glob.glob("runs/e4/*/model.npz"))
    for f in glob.glob("runs/e4/results_*of6.json"):
        rows = json.load(open(f))
        for r in rows:
            name = (f"{r['system']}_d{r['d']}_lam{r['lam']}_sig{r['sigma']}"
                    f"_L{r['n_layers']}_s{r['seed']}")
            run = os.path.join("runs/e4", name)
            if not os.path.exists(os.path.join(run, "model.npz")):
                continue
            cfg = json.load(open(os.path.join(run, "config.json")))
            system = spectrum_system(r["system"])
            params = load_params(os.path.join(run, "model.npz"), cfg["n_layers"])

            (pm, pa2, ploss), _ = predict(SPECTRA[r["system"]], r["d"], r["sigma"], r["lam"])
            r["pred_m"] = pm
            r["pred_a2"] = pa2
            r["pred_loss"] = ploss

            cos, active, eigs = principal_cosines(params, system, pm, r["d"])
            r["numeric_rank"] = active
            r["modal_cos"] = cos.tolist()
            r["modal_cos_min"] = float(cos.min()) if len(cos) else 0.0
            r["metric_eigs_sorted"] = eigs.tolist()
        json.dump(rows, open(f, "w"), indent=2)
    print(f"updated {len(runs)} runs")

    rows = []
    for f in glob.glob("runs/e4/results_*of6.json"):
        rows += json.load(open(f))
    print(f"\n{'system':11s} {'lam':>4} {'sigma':>7} {'dec':>6} {'m*':>3} {'rank':>4} "
          f"{'min cos':>8} {'pred a^2':>9} {'meas a^2':>9}")
    for r in sorted(rows, key=lambda r: (r["system"], r["lam"], r["sigma"], r["decoder"])):
        eigs = np.asarray(r.get("metric_eigs_sorted", []))
        m = r["pred_m"]
        meas = float(np.mean(eigs[:m])) if len(eigs) >= m else float("nan")
        print(f"{r['system']:11s} {r['lam']:>4} {r['sigma']:>7} {r['decoder']:>6} {m:>3} "
              f"{r.get('numeric_rank', 0):>4} {r.get('modal_cos_min', float('nan')):>8.6f} "
              f"{r['pred_a2']:>9.4f} {meas:>9.4f}")


if __name__ == "__main__":
    main()
