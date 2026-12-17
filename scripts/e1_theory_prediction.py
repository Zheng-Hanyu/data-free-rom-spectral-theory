"""P0: predict the E1 effective-rank curve from the physical stiffness spectrum.

No training is involved. For each FEM system we compute the generalised modes of (M, H) at
the equilibrium, feed the d lowest of them to the full-spectrum variational model with
exactly the hyper-parameters of the E1 runs, and compare the predicted curve with the
measured one. Nothing is fitted to the E1 measurements.
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scipy.linalg
import jax.numpy as jnp

from romkin.physics import bistable_bar, cantilever_beam  # noqa: E402
from romkin.simulation import relax, hessian  # noqa: E402
from e4_full_spectrum import solve_full_spectrum  # noqa: E402

SYSTEMS = {"bistable": bistable_bar, "cantilever": cantilever_beam}


def physical_spectrum(system, n_modes, seed=0):
    """Lowest n_modes eigenvalues of the mass-normalised stiffness at the equilibrium."""
    q0 = system.init_state[system.free_idx]
    rng = np.random.default_rng(seed)
    q_eq, e_eq, status = relax(system, q0 + jnp.asarray(rng.normal(size=q0.size) * 1e-3),
                               maxiter=3000)
    H = hessian(system, q_eq)
    H = 0.5 * (H + H.T)
    M = np.asarray(system.mass_free, dtype=np.float64)
    mu, _ = scipy.linalg.eigh(H, np.diag(M))
    return np.maximum(mu, 0.0)[:n_modes], float(e_eq), int(status)


def measured(space, system_name):
    """Per-d mean and std of the measured effective rank from a finished sweep."""
    out = {}
    for run in glob.glob(os.path.join("runs", space, "*")):
        cfg_path = os.path.join(run, "config.json")
        if not os.path.exists(cfg_path):
            continue
        cfg = json.load(open(cfg_path))
        if cfg.get("system") != system_name or cfg.get("latent_dim") is None:
            continue
        final = cfg.get("final") or {}
        if final.get("eff_rank") is None:
            continue
        out.setdefault(cfg["latent_dim"], []).append(final["eff_rank"])
    return {d: (float(np.mean(v)), float(np.std(v)), len(v)) for d, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dims", default="2,4,8,16,32")
    p.add_argument("--n-modes", type=int, default=32)
    p.add_argument("--space", default="rank_d")
    p.add_argument("--out", default="runs/e1_theory")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dims = [int(x) for x in args.dims.split(",")]

    results = {}
    for name, build in SYSTEMS.items():
        system = build()
        # read the hyper-parameters actually used by the E1 runs
        cfg = None
        for run in glob.glob(os.path.join("runs", args.space, f"{name}_*")):
            c = os.path.join(run, "config.json")
            if os.path.exists(c):
                cfg = json.load(open(c))
                break
        if cfg is None:
            print(f"no {args.space} run for {name}, skipping")
            continue
        lam, sigma, batch = cfg["lam"], cfg["sigma"], cfg["batch_size"]

        k, e_eq, status = physical_spectrum(system, args.n_modes)
        print(f"\n=== {name}  n_free={system.n_free}  E_eq={e_eq:.4f} (relax status {status})")
        print(f"    lambda={lam}  sigma={sigma}  batch={batch}")
        print(f"    lowest 12 omega^2: {np.array2string(k[:12], precision=3)}")

        meas = measured(args.space, name)
        rows = []
        for d in dims:
            sol = solve_full_spectrum(k[:d], d, sigma, lam, batch=batch, rho=1.0,
                                      n_train=2**16, n_val=2**18, n_random=2)
            m = meas.get(d)
            rows.append({
                "d": d,
                "pred_reff": sol["entropy_eff_rank"],
                "pred_rank": sol["numerical_rank"],
                "pred_trace": sol["trace"],
                "pred_energy": sol["energy"],
                "pred_F": sol["F_val_qmc"],
                "pred_spectrum": sol["spectrum"],
                "equal_scale_m": sol["equal_scale"]["m"],
                "equal_scale_reff": sol["equal_scale"]["entropy_eff_rank"],
                "meas_reff": m[0] if m else None,
                "meas_std": m[1] if m else None,
                "meas_n": m[2] if m else 0,
            })
            print(f"    d={d:>3}  pred r_eff={sol['entropy_eff_rank']:6.2f} "
                  f"(rank {sol['numerical_rank']}, tr={sol['trace']:.4f}, E={sol['energy']:.4f})"
                  + (f"   measured {m[0]:.2f} ± {m[1]:.2f} (n={m[2]})" if m else ""))
        results[name] = {"lam": lam, "sigma": sigma, "batch": batch,
                         "omega2": k.tolist(), "rows": rows}

    with open(os.path.join(args.out, "prediction.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nwrote {os.path.join(args.out, 'prediction.json')}")


if __name__ == "__main__":
    main()
