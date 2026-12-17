"""E4 (new model): full-spectrum variational prediction of the pull-back metric.

The existing ``scripts/e4_analytic_spectrum.py`` keeps the *equal-scale active-mode*
restriction (all active eigenvalues equal to a common ``a^2``).  This script drops that
restriction and optimises the exact reduced objective of the linear-quadratic theory
directly over the whole metric spectrum ``g in R^d_{>=0}``:

    F(g) = 1/2 sum_i k_i g_i + (lam_eff/4) E_u[ log^2( s^2 sum_i u_i^2 / sum_i g_i u_i^2 ) ]

with ``u ~ N(0, I_d)``.  Writing ``r_i = u_i^2 / sum_j u_j^2 ~ Dirichlet(1/2, ..., 1/2)`` and
``D = sum_i g_i r_i`` this is

    F(g) = 1/2 k^T g + (lam_eff/4) E_r[ log^2( s^2 / D ) ],
    dF/dg_i = 1/2 k_i - (lam_eff/2) E_r[ (r_i / D) log(s^2 / D) ].

Nothing here is fitted: the only inputs are the stiffness spectrum, ``d``, ``sigma`` and
``lam`` (plus the training code's normalisation ``lam_eff = (B-1) lam``, ``s^2 = 2 rho sigma``).

Expectations are estimated on a fixed randomised-Sobol (quasi Monte Carlo) sample of the
Dirichlet(1/2,...,1/2) law and the optimum is *validated on an independent sample*, so a
finite-sample optimum cannot silently overfit the training sample.

Runs on CPU in a couple of minutes; no FEM and no GPU required.

Typical use::

    python scripts/e4_full_spectrum.py --out runs/theory            # all E4 configurations
    python scripts/e4_full_spectrum.py --systems geometric --sigmas 0.1 --lams 0.5
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, lambertw, polygamma
from scipy.stats import norm, qmc

from romkin.physics.analytic import SPECTRA  # noqa: E402

# --------------------------------------------------------------------------------------
# sampling of r ~ Dirichlet(1/2, ..., 1/2)
# --------------------------------------------------------------------------------------


def dirichlet_half_qmc(n, d, seed=0):
    """Randomised Sobol sample of Dirichlet(1/2,...,1/2) in d dimensions.

    r_i = z_i^2 / sum_j z_j^2 with z ~ N(0, I_d); the Sobol points are pushed through the
    inverse normal CDF, which keeps the low-discrepancy structure of the sample.
    """
    eng = qmc.Sobol(d, scramble=True, seed=seed)
    u = np.clip(eng.random(n), 1e-12, 1.0 - 1e-12)
    z2 = norm.ppf(u) ** 2
    return z2 / np.sum(z2, axis=1, keepdims=True)


def dirichlet_half_mc(n, d, seed=0):
    """Plain Monte Carlo sample of Dirichlet(1/2,...,1/2) (independent cross-check)."""
    rng = np.random.default_rng(seed)
    z2 = rng.standard_normal((n, d)) ** 2
    return z2 / np.sum(z2, axis=1, keepdims=True)


def make_samples(n, d, seed=0, method="qmc"):
    return dirichlet_half_qmc(n, d, seed) if method == "qmc" else dirichlet_half_mc(n, d, seed)


# --------------------------------------------------------------------------------------
# objective, gradient, spectrum statistics
# --------------------------------------------------------------------------------------

_D_FLOOR = 1e-250


def objective(g, R, k, s2, ell):
    """F(g) on a fixed sample ``R`` (rows of the Dirichlet sample)."""
    D = np.maximum(R @ np.asarray(g, dtype=float), _D_FLOOR)
    L = np.log(s2 / D)
    return float(0.5 * np.dot(k, g) + 0.25 * ell * np.mean(L * L))


def objective_and_grad(g, R, k, s2, ell):
    """F(g) and dF/dg_i = 1/2 k_i - (ell/2) E[r_i/D log(s^2/D)] on a fixed sample."""
    g = np.asarray(g, dtype=float)
    D = np.maximum(R @ g, _D_FLOOR)
    L = np.log(s2 / D)
    val = 0.5 * float(np.dot(k, g)) + 0.25 * ell * float(np.mean(L * L))
    grad = 0.5 * k - 0.5 * ell * (R.T @ (L / D)) / R.shape[0]
    return val, grad


def _obj_x(x, R, chi, ell):
    """Objective in the dimensionless variable ``x = g / s^2``.

    ``(4/ell) F(s^2 x) = 2 sum_i chi_i x_i + E[log^2(1 / sum_i x_i r_i)]`` with
    ``chi_i = s^2 k_i / ell``.  Optimising in ``x`` keeps the problem O(1) for every
    ``sigma`` and ``lam``; the gradient is exactly ``s^2`` times the gradient in ``g``.
    """
    D = np.maximum(R @ x, _D_FLOOR)
    L = -np.log(D)
    val = 0.5 * ell * float(np.dot(chi, x)) + 0.25 * ell * float(np.mean(L * L))
    grad = 0.5 * ell * chi - 0.5 * ell * (R.T @ (L / D)) / R.shape[0]
    return val, grad


def spectrum_stats(g, tol=1e-6):
    """Entropy effective rank, numerical rank, trace and condition numbers of a spectrum."""
    g = np.sort(np.maximum(np.asarray(g, dtype=float), 0.0))[::-1]
    tot = float(np.sum(g))
    p = g / tot if tot > 0 else np.zeros_like(g)
    nz = p > 0
    reff = float(np.exp(-np.sum(p[nz] * np.log(p[nz]))))
    active = g > tol * g[0] if g[0] > 0 else np.zeros_like(g, dtype=bool)
    num_rank = int(np.sum(active))
    cond_active = float(g[0] / g[active][-1]) if num_rank > 0 else float("nan")
    cond_full = float(g[0] / g[-1]) if g[-1] > tol * g[0] else float("inf")
    return {
        "spectrum": g.tolist(),
        "entropy_eff_rank": reff,
        "participation_ratio": float(np.sum(g) ** 2 / np.sum(g**2)) if tot > 0 else float("nan"),
        "numerical_rank": num_rank,
        "rank_tol_rel": tol,
        "trace": tot,
        "cond_active": cond_active,
        "cond_full": cond_full,
    }


# --------------------------------------------------------------------------------------
# equal-scale reference model (corrected variance term + Lambert W closed form)
# --------------------------------------------------------------------------------------


def equal_scale(k_eigs, d, sigma, lam, batch=32, rho=1.0, lam_eff=None):
    """Exact optimum inside the equal-scale active-mode family.

    ``c_m = psi(d/2) - psi(m/2)``, ``v_m = psi1(m/2) - psi1(d/2)`` (the corrected variance),
    ``w_m = W0(S_m s^2 e^{c_m} / ell)``, ``a_m^2 = ell w_m / S_m`` and
    ``F_m^* = ell/4 (w_m^2 + 2 w_m + v_m)``.
    """
    k = np.sort(np.asarray(k_eigs, dtype=float))[:d]
    s2 = 2.0 * rho * sigma
    ell = (batch - 1) * lam if lam_eff is None else float(lam_eff)
    cands = []
    for m in range(1, d + 1):
        S = float(np.sum(k[:m]))
        c = float(digamma(d / 2.0) - digamma(m / 2.0))
        v = float(polygamma(1, m / 2.0) - polygamma(1, d / 2.0))
        b = s2 * np.exp(c)
        if S == 0.0:
            w, a2 = 0.0, b
        else:
            w = float(lambertw(S * b / ell).real)
            a2 = ell * w / S
        g = np.zeros(d)
        g[:m] = a2
        cands.append({
            "m": m, "a2": a2, "w": w, "c": c, "v": v, "S": S,
            "energy": 0.5 * S * a2,
            "mean_distortion": 0.25 * ell * w * w,
            "variance": 0.25 * ell * v,
            "loss": 0.25 * ell * (w * w + 2.0 * w + v),
            "g": g,
        })
    best = min(cands, key=lambda c: c["loss"])
    return best, cands


# --------------------------------------------------------------------------------------
# full-spectrum solver
# --------------------------------------------------------------------------------------


def solve_full_spectrum(k_eigs, d, sigma, lam, batch=32, rho=1.0, lam_eff=None,
                        n_train=2**17, n_val=2**19, seed=1, val_seed=12345,
                        n_random=1, tol=1e-6, inits=None, verbose=False):
    """Direct optimisation of F over ``g >= 0`` with L-BFGS-B and the analytic gradient.

    Returns a dict with the optimum, its spectrum statistics, the value of the original
    expected loss evaluated on an *independent* sample, and the per-initialisation results.
    """
    k = np.sort(np.asarray(k_eigs, dtype=float))[:d]
    s2 = 2.0 * rho * sigma
    ell = (batch - 1) * lam if lam_eff is None else float(lam_eff)
    chi = s2 * k / ell

    R = dirichlet_half_qmc(n_train, d, seed=seed)
    Rv_qmc = dirichlet_half_qmc(n_val, d, seed=val_seed)
    Rv_mc = dirichlet_half_mc(n_val, d, seed=val_seed + 1)

    eq_best, _ = equal_scale(k, d, sigma, lam, batch=batch, rho=rho, lam_eff=ell)
    if inits is None:
        rng = np.random.default_rng(seed + 7)
        x_eq = np.zeros(d)
        x_eq[: eq_best["m"]] = eq_best["a2"] / s2
        inits = {
            "equal_scale": x_eq,
            "uniform": np.full(d, eq_best["m"] * eq_best["a2"] / d / s2),
        }
        for j in range(n_random):
            inits[f"random{j}"] = rng.uniform(0.1, 2.0, size=d) * eq_best["a2"] / s2

    runs = {}
    best = None
    for name, x0 in inits.items():
        res = minimize(_obj_x, np.asarray(x0, dtype=float), args=(R, chi, ell), jac=True,
                       method="L-BFGS-B", bounds=[(0.0, None)] * d,
                       options=dict(ftol=1e-16, gtol=1e-14, maxiter=5000, maxfun=40000))
        x = np.maximum(res.x, 0.0)
        g = s2 * x
        f_tr = objective(g, R, k, s2, ell)
        f_va = objective(g, Rv_qmc, k, s2, ell)
        proj_grad = np.max(np.abs(np.where(x > 0, res.jac, np.minimum(res.jac, 0.0))))
        runs[name] = {
            "g": g.tolist(), "F_train": f_tr, "F_val_qmc": f_va,
            "nit": int(res.nit), "success": bool(res.success),
            "message": str(res.message), "projected_grad_inf": float(proj_grad),
        }
        if best is None or f_va < best["F_val_qmc"]:
            best = dict(runs[name], init=name)
        if verbose:
            print(f"    init={name:12s} F_train={f_tr:.8f} F_val={f_va:.8f} "
                  f"nit={res.nit:3d} ok={res.success} |proj grad|={proj_grad:.2e}")

    g = np.asarray(best["g"], dtype=float)
    out = spectrum_stats(g, tol=tol)
    out.update({
        "k": k.tolist(), "d": d, "sigma": sigma, "lam": lam, "s2": s2, "lam_eff": ell,
        "chi": chi.tolist(),
        "F_train": best["F_train"],
        "F_val_qmc": best["F_val_qmc"],
        "F_val_mc": objective(g, Rv_mc, k, s2, ell),
        "F_val_qmc_minus_train": best["F_val_qmc"] - best["F_train"],
        "energy": 0.5 * float(np.dot(k, g)),
        "iso_term": best["F_val_qmc"] - 0.5 * float(np.dot(k, g)),
        "best_init": best["init"],
        "n_train": int(n_train), "n_val": int(n_val),
        "inits": runs,
        "max_spread_F_val": float(max(r["F_val_qmc"] for r in runs.values())
                                  - min(r["F_val_qmc"] for r in runs.values())),
        "max_spread_g": float(np.max([np.max(np.abs(np.asarray(r["g"]) - g))
                                      for r in runs.values()])),
    })
    # equal-scale reference evaluated on the same independent sample
    g_eq = eq_best["g"]
    out["equal_scale"] = {
        "m": eq_best["m"], "a2": eq_best["a2"], "loss_analytic": eq_best["loss"],
        "F_val_qmc": objective(g_eq, Rv_qmc, k, s2, ell),
        "F_val_mc": objective(g_eq, Rv_mc, k, s2, ell),
        **spectrum_stats(g_eq, tol=tol),
    }
    return out


def gradient_check(k_eigs, d=6, sigma=0.3, lam=1.0, n=2**12, seed=3):
    """Central finite-difference check of the analytic gradient."""
    k = np.sort(np.asarray(k_eigs, dtype=float))[:d]
    s2 = 2.0 * sigma
    ell = 31.0 * lam
    R = dirichlet_half_qmc(n, d, seed=seed)
    rng = np.random.default_rng(0)
    g = rng.uniform(0.2, 1.5, size=d) * s2
    _, grad = objective_and_grad(g, R, k, s2, ell)
    num = np.zeros(d)
    h = 1e-6 * s2
    for i in range(d):
        gp, gm = g.copy(), g.copy()
        gp[i] += h
        gm[i] -= h
        num[i] = (objective(gp, R, k, s2, ell) - objective(gm, R, k, s2, ell)) / (2 * h)
    return {"grad_analytic": grad.tolist(), "grad_fd": num.tolist(),
            "max_rel_err": float(np.max(np.abs(num - grad) / np.maximum(np.abs(grad), 1e-30)))}


# --------------------------------------------------------------------------------------
# comparison against the measured E4 runs
# --------------------------------------------------------------------------------------


def load_e4_rows(runs_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(runs_dir, "results_*of6.json"))):
        rows += json.load(open(f))
    for r in rows:
        name = (f"{r['system']}_d{r['d']}_lam{r['lam']}_sig{r['sigma']}"
                f"_L{r['n_layers']}_s{r['seed']}")
        r["run_dir"] = os.path.join(runs_dir, name)
        r["train_loss"], r["val_energy"], r["val_expand"] = _last_train_row(r["run_dir"])
    return rows


def _last_train_row(run_dir):
    import csv

    path = os.path.join(run_dir, "train.csv")
    if not os.path.exists(path):
        return None, None, None
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None, None, None
    last = rows[-1]
    try:
        return (float(last["loss"]), float(last["energy"]), float(last["expand"]))
    except (KeyError, ValueError):
        return None, None, None


def _fmt(x, w=9, p=4):
    return " " * w if x is None else f"{x:{w}.{p}f}"


def compare(rows, out_dir=None, **solver_kwargs):
    """Solve the full-spectrum model for every measured configuration and print a table."""
    keys = sorted({(r["system"], r["d"], r["lam"], r["sigma"]) for r in rows})
    results = {}
    for system, d, lam, sigma in keys:
        k = SPECTRA[system]
        sol = solve_full_spectrum(k, d, sigma, lam, **solver_kwargs)
        results[f"{system}_d{d}_lam{lam}_sig{sigma}"] = sol
        print(f"\n=== {system}  d={d}  lam={lam}  sigma={sigma}  "
              f"(lam_eff={sol['lam_eff']:.4g}, s^2={sol['s2']:.4g}) ===")
        print(f"  full-spectrum  g* = {np.array2string(np.asarray(sol['spectrum']), precision=5)}")
        print(f"                 r_eff={sol['entropy_eff_rank']:.4f}  num_rank={sol['numerical_rank']}"
              f"  tr={sol['trace']:.5f}  cond(active)={sol['cond_active']:.4g}"
              f"  E_pot={sol['energy']:.5f}  F={sol['F_val_qmc']:.5f}")
        es = sol["equal_scale"]
        print(f"  equal-scale    m*={es['m']}  a^2={es['a2']:.6f}  r_eff={es['entropy_eff_rank']:.4f}"
              f"  tr={es['trace']:.5f}  F={es['F_val_qmc']:.5f} (analytic {es['loss_analytic']:.5f})")
        for r in rows:
            if (r["system"], r["d"], r["lam"], r["sigma"]) != (system, d, lam, sigma):
                continue
            meas = spectrum_stats(np.asarray(r["metric_spectrum"]))
            print(f"  measured {r['decoder']:6s} g  = "
                  f"{np.array2string(np.asarray(meas['spectrum']), precision=5)}")
            print(f"                 r_eff(pt)={r['eff_rank_pointwise']:.4f}"
                  f"  r_eff(mean)={r['eff_rank_of_mean']:.4f}"
                  f"  r_eff(spectrum)={meas['entropy_eff_rank']:.4f}"
                  f"  num_rank={meas['numerical_rank']}  tr={r['metric_trace']:.5f}"
                  f"  E_pot={r['energy']:.5f}  train_loss={_fmt(r['train_loss'])}")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "full_spectrum.json")
        with open(path, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nwrote {path}")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--systems", default="uniform,three_soft,geometric")
    p.add_argument("--dims", default="8")
    p.add_argument("--lams", default="0.5,8.0")
    p.add_argument("--sigmas", default="0.001,0.01,0.1,1.0,10.0")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--n-train", type=int, default=2**17)
    p.add_argument("--n-val", type=int, default=2**19)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--n-random", type=int, default=1)
    p.add_argument("--compare", default=None, help="runs/e4 directory with results_*of6.json")
    p.add_argument("--out", default=None, help="directory for the JSON output")
    p.add_argument("--grad-check", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    if args.grad_check:
        print("gradient check:", json.dumps(gradient_check(SPECTRA["geometric"]), indent=1))
        return

    if args.compare:
        rows = load_e4_rows(args.compare)
        compare(rows, out_dir=args.out, batch=args.batch, rho=args.rho,
                n_train=args.n_train, n_val=args.n_val, seed=args.seed,
                n_random=args.n_random, verbose=args.verbose)
        return

    kinds = [s for s in args.systems.split(",") if s in SPECTRA]
    results = {}
    for kind in kinds:
        for d in [int(x) for x in args.dims.split(",")]:
            for lam in [float(x) for x in args.lams.split(",")]:
                for sigma in [float(x) for x in args.sigmas.split(",")]:
                    sol = solve_full_spectrum(SPECTRA[kind], d, sigma, lam, batch=args.batch,
                                              rho=args.rho, n_train=args.n_train,
                                              n_val=args.n_val, seed=args.seed,
                                              n_random=args.n_random, verbose=args.verbose)
                    key = f"{kind}_d{d}_lam{lam}_sig{sigma}"
                    results[key] = sol
                    print(f"{key:38s} r_eff={sol['entropy_eff_rank']:.4f} "
                          f"num_rank={sol['numerical_rank']} tr={sol['trace']:.5f} "
                          f"cond={sol['cond_active']:.4g} F={sol['F_val_qmc']:.5f}")
                    print("    g* =", np.array2string(np.asarray(sol["spectrum"]), precision=5))
                    print(f"    equal-scale m*={sol['equal_scale']['m']} "
                          f"a^2={sol['equal_scale']['a2']:.6f} F={sol['equal_scale']['F_val_qmc']:.5f}")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, "full_spectrum.json")
        with open(path, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
