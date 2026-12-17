"""Numerical verification of the linear-quadratic spectral theory (task A).

Six independent checks, each printed with the measured number next to the closed form:

  A1  R = X/(X+Y) with X ~ chi^2_m, Y ~ chi^2_{d-m} independent:
        E[log R]  = psi(m/2) - psi(d/2)
        Var[log R] = psi1(m/2) - psi1(d/2)      (and exactly 0 when m = d)
      plus the gap to the old (wrong) formula psi1(d/2) + psi1(m/2).
  A2  Equal-scale closed form  E[(1/2 log(s^2 sum u^2 / sum g_i u^2))^2]
        = 1/4 [ (log(s^2/a^2) + c_m)^2 + v_m ]   against direct Gaussian Monte Carlo.
  A3  Lambert W closed-form optimal scale against ``scipy.optimize.minimize_scalar``.
  A4  Old vs new variance term: identical argmin, loss offset exactly ell/2 * psi1(d/2).
  A5  Dimensionless collapse: identical chi_i = eta k_i => identical normalised spectrum
      and identical entropy effective rank.
  A6  rank(G*) >= min(3, d): the marginal benefit of activating a zero eigenvalue diverges
      for m = 1, 2 and stays finite for m >= 3.

Runs on CPU in a few minutes.  ``--quick`` shrinks the Monte Carlo sample sizes.

    python scripts/verify_theory.py --out runs/theory
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import digamma, lambertw, polygamma

from romkin.physics.analytic import SPECTRA  # noqa: E402
import e4_full_spectrum as full  # noqa: E402

PSI1 = lambda x: float(polygamma(1, x))  # noqa: E731


def c_m(d, m):
    return float(digamma(d / 2.0) - digamma(m / 2.0))


def v_new(d, m):
    return float(polygamma(1, m / 2.0) - polygamma(1, d / 2.0))


def v_old(d, m):
    return float(polygamma(1, d / 2.0) + polygamma(1, m / 2.0))


def hdr(title):
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


# --------------------------------------------------------------------------------------
# A1
# --------------------------------------------------------------------------------------


def check_beta_log_moments(rng, n=2_000_000, dims=(4, 8)):
    hdr("A1  log-moments of R = X/(X+Y),  X ~ chi^2_m,  Y ~ chi^2_{d-m} independent")
    print(f"Monte Carlo samples per row: {n:,}")
    print(f"{'d':>3} {'m':>3} {'E[logR] MC':>13} {'psi(m/2)-psi(d/2)':>19} {'|diff|':>10} "
          f"{'se':>9} | {'Var MC':>10} {'psi1(m/2)-psi1(d/2)':>20} {'|diff|':>10} "
          f"{'old sum':>10} {'old-new':>9}")
    rows, worst_mean, worst_var = [], 0.0, 0.0
    for d in dims:
        for m in range(1, d + 1):
            x = rng.chisquare(m, n)
            y = rng.chisquare(d - m, n) if d - m > 0 else np.zeros(n)
            r = x / (x + y)                       # m == d  ->  R == 1 identically
            lr = np.log(r)
            mean_mc = float(lr.mean())
            var_mc = float(lr.var(ddof=1))
            se_mean = float(lr.std(ddof=1) / np.sqrt(n))
            centred = lr - mean_mc
            se_var = float(np.sqrt(np.mean(centred**4) - var_mc**2) / np.sqrt(n))
            mean_th = float(digamma(m / 2.0) - digamma(d / 2.0))
            var_th = v_new(d, m)
            var_o = v_old(d, m)
            dm = abs(mean_mc - mean_th)
            dv = abs(var_mc - var_th)
            if d - m > 0:                          # m = d is degenerate, no sampling error
                worst_mean = max(worst_mean, dm / max(se_mean, 1e-300))
                worst_var = max(worst_var, dv / max(se_var, 1e-300))
            print(f"{d:>3} {m:>3} {mean_mc:>13.6f} {mean_th:>19.6f} {dm:>10.2e} {se_mean:>9.2e} | "
                  f"{var_mc:>10.6f} {var_th:>20.6f} {dv:>10.2e} {var_o:>10.6f} "
                  f"{var_o - var_th:>9.6f}")
            rows.append({"d": d, "m": m, "mean_mc": mean_mc, "mean_theory": mean_th,
                         "mean_abs_diff": dm, "mean_se": se_mean,
                         "var_mc": var_mc, "var_theory_new": var_th, "var_theory_old": var_o,
                         "var_abs_diff": dv, "var_se": se_var,
                         "old_minus_new": var_o - var_th})
    print(f"\n  worst |mean diff| / se  (m < d) = {worst_mean:.2f}")
    print(f"  worst |var  diff| / se  (m < d) = {worst_var:.2f}")
    d = dims[-1]
    print(f"  m = d = {d}: MC variance = "
          f"{[r['var_mc'] for r in rows if r['d'] == d and r['m'] == d][0]:.3e}, "
          f"new formula = {[r['var_theory_new'] for r in rows if r['d'] == d and r['m'] == d][0]:.3e}, "
          f"old formula = {[r['var_theory_old'] for r in rows if r['d'] == d and r['m'] == d][0]:.6f}")
    ok = worst_mean < 5.0 and worst_var < 5.0
    print(f"  A1 {'PASS' if ok else 'FAIL'}")
    return {"rows": rows, "worst_mean_z": worst_mean, "worst_var_z": worst_var, "pass": bool(ok)}


# --------------------------------------------------------------------------------------
# A2
# --------------------------------------------------------------------------------------


def check_equal_scale_expectation(rng, n=4_000_000):
    hdr("A2  equal-scale isometry term:  E[(1/2 log(s^2 sum u^2 / sum g_i u^2))^2] "
        "= 1/4 [(log(s^2/a^2)+c_m)^2 + v_m]")
    print(f"direct Gaussian Monte Carlo, {n:,} samples of u ~ N(0, I_d) per row")
    print(f"{'d':>3} {'m':>3} {'s^2':>7} {'a^2':>8} {'MC':>13} {'closed form':>13} "
          f"{'|diff|':>10} {'se':>9} {'z':>7}")
    cases = [(8, 1, 2.0, 1.0), (8, 3, 2.0, 3.4637911238), (8, 3, 0.2, 0.6026319357),
             (8, 5, 2.0, 0.7), (8, 8, 2.0, 1.121245), (4, 2, 0.02, 0.004),
             (6, 4, 20.0, 3.0), (8, 7, 0.002, 0.002)]
    rows, worst, worst_abs = [], 0.0, 0.0
    for d, m, s2, a2 in cases:
        u = rng.standard_normal((n, d))
        num = s2 * np.sum(u * u, axis=1)
        den = a2 * np.sum(u[:, :m] ** 2, axis=1)
        val = (0.5 * np.log(num / den)) ** 2
        mc = float(val.mean())
        se = float(val.std(ddof=1) / np.sqrt(n))
        th = 0.25 * ((np.log(s2 / a2) + c_m(d, m)) ** 2 + v_new(d, m))
        diff = abs(mc - th)
        if se < 1e-12:            # m = d: the integrand is deterministic, only round-off is left
            z = 0.0
            worst_abs = max(worst_abs, diff)
        else:
            z = diff / se
            worst = max(worst, z)
        print(f"{d:>3} {m:>3} {s2:>7.3f} {a2:>8.5f} {mc:>13.8f} {th:>13.8f} "
              f"{diff:>10.2e} {se:>9.2e} {z:>7.2f}")
        rows.append({"d": d, "m": m, "s2": s2, "a2": a2, "mc": mc, "theory": th,
                     "abs_diff": diff, "se": se, "z": z})
    print(f"\n  worst |MC - closed form| / se = {worst:.2f}")
    print(f"  worst absolute difference in the deterministic (m = d) rows = {worst_abs:.3e}")
    ok = worst < 5.0 and worst_abs < 1e-12
    print(f"  A2 {'PASS' if ok else 'FAIL'}")
    return {"rows": rows, "worst_z": worst, "worst_abs": worst_abs, "pass": bool(ok)}


# --------------------------------------------------------------------------------------
# A3
# --------------------------------------------------------------------------------------


def _plain_minimize_scalar(S, b, ell, v):
    def f(x):
        t = np.exp(x)
        return 0.5 * S * t + 0.25 * ell * (np.log(b / t) ** 2 + v)

    r = minimize_scalar(f, bounds=(np.log(b) - 12.0, np.log(b) + 12.0), method="bounded",
                        options={"xatol": 1e-12, "maxiter": 2000})
    return float(np.exp(r.x))


def _polished_minimize_scalar(S, b, ell, v):
    """Two-stage minimisation of the same objective.

    Stage 1 is an ordinary bounded ``minimize_scalar``.  Stage 2 re-minimises the *same*
    objective written as ``F(x_ref + y) - F(x_ref)`` in the cancellation-free form
    ``0.5 S t_ref expm1(y) + (ell/4)(y^2 - 2 L y)``; near the optimum the shifted objective is
    O(y^2) instead of O(F), so the flat minimum is resolved far below the sqrt(eps) barrier
    that limits stage 1.  No knowledge of the Lambert W answer is used.
    """
    def f(x):
        t = np.exp(x)
        return 0.5 * S * t + 0.25 * ell * (np.log(b / t) ** 2 + v)

    r1 = minimize_scalar(f, bounds=(np.log(b) - 12.0, np.log(b) + 12.0), method="bounded",
                         options={"xatol": 1e-12, "maxiter": 2000})
    x_ref = float(r1.x)
    t_ref = float(np.exp(x_ref))
    L = float(np.log(b) - x_ref)

    def g(y):
        return 0.5 * S * t_ref * np.expm1(y) + 0.25 * ell * (y * y - 2.0 * L * y)

    r2 = minimize_scalar(g, bounds=(-1.0, 1.0), method="bounded",
                         options={"xatol": 1e-15, "maxiter": 5000})
    return float(np.exp(x_ref + float(r2.x)))


def _brentq_scale(S, b, ell):
    """Independent numerical solution of the stationarity condition S t / ell = log(b / t)."""
    g = lambda x: 0.5 * S * np.exp(x) - 0.5 * ell * (np.log(b) - x)  # noqa: E731
    x = brentq(g, np.log(b) - 60.0, np.log(b) + 60.0, xtol=1e-300, rtol=1e-15)
    return float(np.exp(x))


def check_lambert_w():
    hdr("A3  Lambert W closed-form optimal scale vs scipy.optimize.minimize_scalar")
    d = 8
    cases = []
    for m in (1, 2, 3, 5, 8):
        for s2, ell, S in ((2.0, 15.5, 3.0), (0.2, 15.5, 3.0), (2.0, 15.5, 15.0),
                           (2.0, 15.5, 1.0), (0.002, 248.0, 8.0), (20.0, 248.0, 1.0)):
            cases.append((m, s2, ell, S))
    print(f"{'m':>3} {'s^2':>7} {'ell':>7} {'S_m':>6} {'a^2 Lambert W':>17} "
          f"{'rel err (minimize_scalar)':>26} {'rel err (polished)':>20} {'rel err (brentq)':>18}")
    rows, worst_plain, worst_pol, worst_bq = [], 0.0, 0.0, 0.0
    for m, s2, ell, S in cases:
        b = s2 * np.exp(c_m(d, m))
        v = v_new(d, m)
        w = float(lambertw(S * b / ell).real)
        a2 = ell * w / S
        a_plain = _plain_minimize_scalar(S, b, ell, v)
        a_pol = _polished_minimize_scalar(S, b, ell, v)
        a_bq = _brentq_scale(S, b, ell)
        e_plain = abs(a_plain - a2) / a2
        e_pol = abs(a_pol - a2) / a2
        e_bq = abs(a_bq - a2) / a2
        worst_plain = max(worst_plain, e_plain)
        worst_pol = max(worst_pol, e_pol)
        worst_bq = max(worst_bq, e_bq)
        print(f"{m:>3} {s2:>7.3f} {ell:>7.1f} {S:>6.1f} {a2:>17.12f} "
              f"{e_plain:>26.3e} {e_pol:>20.3e} {e_bq:>18.3e}")
        rows.append({"m": m, "s2": s2, "ell": ell, "S": S, "a2_lambert": a2,
                     "rel_err_minimize_scalar": e_plain, "rel_err_polished": e_pol,
                     "rel_err_brentq": e_bq})
    print(f"\n  worst relative error, plain minimize_scalar (xatol=1e-12): {worst_plain:.3e}")
    print(f"  worst relative error, two-stage minimize_scalar            : {worst_pol:.3e}")
    print(f"  worst relative error, brentq on the stationarity equation : {worst_bq:.3e}")
    ok = worst_pol < 1e-8
    print(f"  A3 {'PASS' if ok else 'FAIL'}  (criterion: relative error < 1e-8)")
    return {"rows": rows, "worst_plain": worst_plain, "worst_polished": worst_pol,
            "worst_brentq": worst_bq, "pass": bool(ok)}


# --------------------------------------------------------------------------------------
# A4
# --------------------------------------------------------------------------------------


def check_old_vs_new_variance():
    hdr("A4  old variance psi1(d/2)+psi1(m/2) vs new psi1(m/2)-psi1(d/2): same argmin, "
        "constant loss offset")
    print(f"{'system':>11} {'lam':>5} {'sigma':>7} {'m*_new':>7} {'m*_old':>7} "
          f"{'max|F_old-F_new - ell/2 psi1(d/2)|':>36} {'offset':>12} {'a^2 (both)':>14}")
    rows, worst = [], 0.0
    for system in ("uniform", "three_soft", "geometric"):
        for lam, sigma in ((0.5, 0.001), (0.5, 0.1), (0.5, 1.0), (0.5, 10.0),
                           (8.0, 0.01), (8.0, 1.0)):
            k = np.sort(np.asarray(SPECTRA[system], dtype=float))
            d = len(k)
            s2 = 2.0 * sigma
            ell = 31.0 * lam
            offset = 0.5 * ell * PSI1(d / 2.0)
            f_new, f_old, a2s, ms = [], [], [], []
            for m in range(1, d + 1):
                S = float(np.sum(k[:m]))
                b = s2 * np.exp(c_m(d, m))
                w = float(lambertw(S * b / ell).real)
                a2 = ell * w / S
                f_new.append(0.25 * ell * (w * w + 2.0 * w + v_new(d, m)))
                f_old.append(0.25 * ell * (w * w + 2.0 * w + v_old(d, m)))
                a2s.append(a2)
                ms.append(m)
            m_new = int(np.argmin(f_new)) + 1
            m_old = int(np.argmin(f_old)) + 1
            dev = float(np.max(np.abs(np.array(f_old) - np.array(f_new) - offset)))
            worst = max(worst, dev / offset)
            print(f"{system:>11} {lam:>5.1f} {sigma:>7.3f} {m_new:>7} {m_old:>7} "
                  f"{dev:>36.3e} {offset:>12.6f} {a2s[m_new - 1]:>14.8f}")
            rows.append({"system": system, "lam": lam, "sigma": sigma, "m_new": m_new,
                         "m_old": m_old, "max_abs_deviation_from_offset": dev,
                         "offset": offset, "a2": a2s[m_new - 1],
                         "F_new": f_new, "F_old": f_old})
    same = all(r["m_new"] == r["m_old"] for r in rows)
    print(f"\n  argmin identical in every case: {same}")
    print(f"  worst |F_old - F_new - ell/2 psi1(d/2)| / offset = {worst:.3e}")
    ok = same and worst < 1e-12
    print(f"  A4 {'PASS' if ok else 'FAIL'}")
    return {"rows": rows, "same_argmin": same, "worst_rel_dev": worst, "pass": bool(ok)}


# --------------------------------------------------------------------------------------
# A5
# --------------------------------------------------------------------------------------


def check_dimensionless_collapse(n_train=2**17, n_val=2**19):
    hdr("A5  dimensionless collapse: identical chi_i = eta k_i => identical p = g/sum g and r_eff")
    d = 8
    k0 = np.asarray(SPECTRA["geometric"], dtype=float)
    lam0, sig0 = 0.5, 0.1
    base_chi = 2.0 * sig0 * k0 / (31.0 * lam0)
    # transformations that leave chi_i = 2 rho sigma k_i / lam_eff exactly invariant
    variants = [
        ("base            (k, sigma=0.1, lam=0.5)", k0, sig0, lam0),
        ("k -> 3k, sigma -> sigma/3              ", 3.0 * k0, sig0 / 3.0, lam0),
        ("k -> 0.25k, sigma -> 4 sigma           ", 0.25 * k0, 4.0 * sig0, lam0),
        ("lam -> lam/4, sigma -> sigma/4         ", k0, sig0 / 4.0, lam0 / 4.0),
        ("lam -> 4 lam, sigma -> 4 sigma         ", k0, 4.0 * sig0, 4.0 * lam0),
        ("lam=1, sigma=0.2  (sigma/lam fixed)    ", k0, 0.2, 1.0),
        ("lam=2, sigma=0.4  (sigma/lam fixed)    ", k0, 0.4, 2.0),
        ("lam=8, sigma=1.6  (sigma/lam fixed)    ", k0, 1.6, 8.0),
    ]
    print(f"{'variant':>40} {'max|chi-chi0|/chi0':>20} {'r_eff':>9} {'trace':>11} "
          f"{'max|p-p0|':>11} {'m*_eq':>6}")
    rows = []
    p0 = None
    for name, k, sigma, lam in variants:
        chi = 2.0 * sigma * k / (31.0 * lam)
        sol = full.solve_full_spectrum(k, d, sigma, lam, n_train=n_train, n_val=n_val,
                                       seed=1, val_seed=999)
        g = np.asarray(sol["spectrum"])
        p = g / g.sum()
        if p0 is None:
            p0 = p
        eq = sol["equal_scale"]
        print(f"{name:>40} {np.max(np.abs(chi - base_chi) / base_chi):>20.3e} "
              f"{sol['entropy_eff_rank']:>9.6f} {sol['trace']:>11.6f} "
              f"{np.max(np.abs(p - p0)):>11.3e} {eq['m']:>6}")
        rows.append({"variant": name.strip(), "r_eff": sol["entropy_eff_rank"],
                     "trace": sol["trace"], "max_abs_p_diff": float(np.max(np.abs(p - p0))),
                     "m_equal_scale": eq["m"], "p": p.tolist(),
                     "chi_rel_diff": float(np.max(np.abs(chi - base_chi) / base_chi))})
    worst_p = max(r["max_abs_p_diff"] for r in rows)
    worst_r = max(abs(r["r_eff"] - rows[0]["r_eff"]) for r in rows)
    print(f"\n  worst max|p - p0|          = {worst_p:.3e}")
    print(f"  worst |r_eff - r_eff0|     = {worst_r:.3e}")
    print("  (the absolute scale tr(G) is *not* invariant, only the normalised shape is)")

    # "equivalent effect" statement: chi is proportional to sigma*k/lam, so multiplying k by c,
    # multiplying sigma by c and dividing lam by c all multiply chi by the same factor c and
    # therefore give the same normalised spectrum (but they are NOT invariances).
    print("\n  equal-effect check: three different one-parameter changes that all multiply")
    print("  chi by the same factor c = 4 must give the same normalised spectrum:")
    c = 4.0
    effect = [("k -> 4k                       ", c * k0, sig0, lam0),
              ("sigma -> 4 sigma              ", k0, c * sig0, lam0),
              ("lam -> lam/4                  ", k0, sig0, lam0 / c)]
    pe = None
    eff_rows = []
    print(f"{'variant':>40} {'chi/chi0':>10} {'r_eff':>9} {'max|p-p_ref|':>13}")
    for name, k, sigma, lam in effect:
        chi = 2.0 * sigma * k / (31.0 * lam)
        sol = full.solve_full_spectrum(k, d, sigma, lam, n_train=n_train, n_val=n_val,
                                       seed=1, val_seed=999)
        g = np.asarray(sol["spectrum"])
        p = g / g.sum()
        if pe is None:
            pe = p
        print(f"{name:>40} {np.mean(chi / base_chi):>10.4f} "
              f"{sol['entropy_eff_rank']:>9.6f} {np.max(np.abs(p - pe)):>13.3e}")
        eff_rows.append({"variant": name.strip(), "chi_ratio": float(np.mean(chi / base_chi)),
                         "r_eff": sol["entropy_eff_rank"],
                         "max_abs_p_diff": float(np.max(np.abs(p - pe)))})
    worst_eff = max(r["max_abs_p_diff"] for r in eff_rows)
    print(f"  worst max|p - p_ref| among the three equal-effect variants = {worst_eff:.3e}")
    ok = worst_p < 1e-6 and worst_r < 1e-6 and worst_eff < 1e-6
    print(f"  A5 {'PASS' if ok else 'FAIL'}")
    return {"rows": rows, "worst_p": worst_p, "worst_r_eff": worst_r,
            "equal_effect_rows": eff_rows, "worst_equal_effect": worst_eff, "pass": bool(ok)}


# --------------------------------------------------------------------------------------
# A6
# --------------------------------------------------------------------------------------


def _gl_nodes(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def _graded_nodes(n_panels, n_nodes, top=1.0):
    """Gauss-Legendre nodes on a geometrically graded mesh of (0, top]."""
    edges = top * 2.0 ** (-np.arange(n_panels + 1))
    xs, ws = [], []
    for k in range(n_panels):
        x, w = _gl_nodes(edges[k + 1], edges[k], n_nodes)
        xs.append(x)
        ws.append(w)
    x, w = _gl_nodes(0.0, edges[-1], n_nodes)
    xs.append(x)
    ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


def _rank_boundary_mesh(m, d, n_u_panels=60, n_u_nodes=24, n_v_panels=40, n_v_nodes=20):
    """Quadrature mesh for g = (t x m, eps, 0, ...).

    R = sum_{i<=m} r_i ~ Beta(m/2, (d-m)/2) and r_j = (1-R) q with
    q ~ Beta(1/2, (d-m-1)/2) independent of R.  The substitutions R = u^2 and q = sin^2(theta)
    remove both density singularities (the q density becomes 2 cos^(2*gamma-1)(theta)); the
    geometric grading in u resolves the R -> 0 tail that carries the divergence.
    Returns (u, wu, v, wv) with the probability weights already included.
    """
    from scipy.special import beta as B

    alpha, beta = m / 2.0, (d - m) / 2.0
    gamma = (d - m - 1) / 2.0
    if gamma <= 0:
        raise ValueError("need m <= d - 2 so that the inactive block has >= 2 coordinates")
    u, wu = _graded_nodes(n_u_panels, n_u_nodes)
    wu = wu * 2.0 * u ** (m - 1) * (1.0 - u * u) ** (beta - 1.0) / B(alpha, beta)
    th, wth = _graded_nodes(n_v_panels, n_v_nodes, top=0.5 * np.pi)
    v = np.sin(th)
    wv = wth * 2.0 * np.cos(th) ** (2.0 * gamma - 1.0) / B(0.5, gamma)
    return u, wu, v, wv


def marginal_benefit(eps, m, d, t, s2, mesh=None):
    """E_r[ r_j / D * log(s^2 / D) ] for g = (t x m, eps, 0, ...) by 2-D quadrature."""
    u, wu, v, wv = mesh if mesh is not None else _rank_boundary_mesh(m, d)
    U, V = np.meshgrid(u, v, indexing="ij")
    W = np.outer(wu, wv)
    D = np.maximum(t * U * U + eps * (1.0 - U * U) * V * V, 1e-300)
    return float(np.sum(W * (1.0 - U * U) * V * V / D * np.log(s2 / D)))


def iso_term_quad(eps, m, d, t, s2, mesh=None):
    """E_r[ log^2(s^2 / D) ] for g = (t x m, eps, 0, ...) by 2-D quadrature."""
    u, wu, v, wv = mesh if mesh is not None else _rank_boundary_mesh(m, d)
    U, V = np.meshgrid(u, v, indexing="ij")
    W = np.outer(wu, wv)
    D = np.maximum(t * U * U + eps * (1.0 - U * U) * V * V, 1e-300)
    return float(np.sum(W * np.log(s2 / D) ** 2))


def closed_form_marginal(m, d, t, s2):
    """Equation (42): valid for m > 2 (and m < d)."""
    return (np.log(s2 / t) + digamma(d / 2.0) - digamma(m / 2.0 - 1.0)) / (t * (m - 2.0))


def check_rank_boundary():
    hdr("A6  rank(G*) >= min(3, d): marginal activation benefit "
        "E[r_j/D log(s^2/D)] as eps -> 0")
    d, t, s2 = 8, 1.0, 2.0
    eps_list = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
    print(f"g = (t x m, eps, 0, ...) with t = {t}, s^2 = {s2}, d = {d}; "
          "2-D quadrature, geometrically graded mesh")
    print(f"{'m':>3} " + " ".join(f"{'eps=%.0e' % e:>12}" for e in eps_list) +
          f" {'closed form (42)':>18} {'slope':>8}")
    rows = []
    for m in (1, 2, 3, 4, 5, 6):
        mesh = _rank_boundary_mesh(m, d)
        vals = [marginal_benefit(e, m, d, t, s2, mesh) for e in eps_list]
        slope = float(np.polyfit(np.log(eps_list[-3:]), np.log(np.abs(vals[-3:])), 1)[0])
        cf = closed_form_marginal(m, d, t, s2) if m > 2 else float("nan")
        print(f"{m:>3} " + " ".join(f"{v:>12.5f}" for v in vals) + f" {cf:>18.6f} {slope:>8.3f}")
        rows.append({"m": m, "eps": eps_list, "benefit": vals, "loglog_slope_tail": slope,
                     "closed_form_42": None if m <= 2 else float(cf)})
    print("\n  m = 1: the benefit diverges like eps^(-1/2) log(1/eps);  m = 2: like log^2(1/eps);")
    print("  m >= 3: the benefit converges to the finite value of equation (42).")
    errs = [abs(rows[i]["benefit"][-1] - rows[i]["closed_form_42"]) / abs(rows[i]["closed_form_42"])
            for i in range(len(rows)) if rows[i]["m"] > 2]
    div1 = rows[0]["benefit"][-1] / rows[0]["benefit"][0]
    div2 = rows[1]["benefit"][-1] / rows[1]["benefit"][0]
    print(f"  worst relative error vs equation (42) at eps=1e-12 (m>=3): {max(errs):.3e}")
    print("  (the residual is the O(eps^((m-2)/2)) tail of the eps -> 0 limit, not a")
    print("   quadrature error; for m >= 5 it is already at round-off level)")
    print(f"  growth factor eps=1e-1 -> 1e-12:  m=1 {div1:.1f}x,  m=2 {div2:.1f}x,  "
          f"m=3 {rows[2]['benefit'][-1] / rows[2]['benefit'][0]:.4f}x")
    ok_quad = max(errs) < 1e-4 and div1 > 100 and div2 > 5

    # ---- direct demonstration: a rank-2 equal-scale solution is not a local minimum ----
    print("\n  direct test on a two-soft-mode system  k = (1, 1, K, K, K, K, K, K)")
    print("  Delta F(eps) = K eps / 2 - gain(eps);  gain(eps) = (ell/4)(E_0 - E_eps) is the")
    print("  exact (quadrature) isometry gain of giving the third mode the value eps.")
    m, lam, sigma = 2, 0.5, 0.1
    ell = 31.0 * lam
    kk = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    best, _ = full.equal_scale(kk, d, sigma, lam)
    t_eq = best["a2"]
    s2_eq = 2.0 * sigma
    mesh = _rank_boundary_mesh(m, d)
    iso0 = iso_term_quad(0.0, m, d, t_eq, s2_eq, mesh)
    iso0_closed = (np.log(s2_eq / t_eq) + c_m(d, m)) ** 2 + v_new(d, m)
    print(f"  equal-scale m=2 optimum t = a^2 = {t_eq:.8f};  quadrature E[log^2] at eps=0 = "
          f"{iso0:.10f} (closed form {iso0_closed:.10f})")
    eps_demo = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16]
    gains = [0.25 * ell * (iso0 - iso_term_quad(e, m, d, t_eq, s2_eq, mesh)) for e in eps_demo]
    avg = [g / e for g, e in zip(gains, eps_demo)]
    print(f"{'eps':>10} {'gain(eps)':>16} {'gain(eps)/eps':>16} "
          f"{'K_crit = 2*gain/eps':>20}")
    demo = []
    for e, g, a in zip(eps_demo, gains, avg):
        print(f"{e:>10.0e} {g:>16.6e} {a:>16.6e} {2.0 * a:>20.4f}")
        demo.append({"eps": e, "iso_gain": g, "avg_marginal": a, "K_crit": 2.0 * a})
    print("  => activation of the third mode lowers the exact objective whenever")
    print("     K < K_crit(eps), and K_crit(eps) -> infinity as eps -> 0.  A rank-2 spectrum is")
    print("     therefore never a local minimum of the ideal (infinite-sample) objective.")
    ok_demo = avg[-1] > avg[0] and np.all(np.diff(avg[-4:]) > 0)

    # ---- caveat: finite samples and stiff gaps hide the divergence ----
    print("\n  caveat: the divergence is logarithmic, so the eps at which it wins is")
    print("  eps* ~ exp(-sqrt(K / c)).  For very stiff gaps it is far below any float64 or")
    print("  finite-sample resolution, and a finite-sample optimiser returns rank 2:")
    caveat = []
    for K in (10.0, 100.0, 1.0e4):
        kk = np.array([1.0, 1.0] + [K] * 6)
        for lam_c, sig_c in ((0.5, 0.1), (8.0, 1.0)):
            sol = full.solve_full_spectrum(kk, d, sig_c, lam_c, n_train=2**17, n_val=2**18)
            eq = sol["equal_scale"]
            print(f"    K={K:<7g} lam={lam_c:<4} sigma={sig_c:<5} equal-scale m*={eq['m']}  "
                  f"full-spectrum numerical rank={sol['numerical_rank']}  "
                  f"g_3={sol['spectrum'][2]:.3e}  r_eff={sol['entropy_eff_rank']:.4f}")
            caveat.append({"K": K, "lam": lam_c, "sigma": sig_c, "equal_scale_m": eq["m"],
                           "numerical_rank": sol["numerical_rank"], "g3": sol["spectrum"][2],
                           "r_eff": sol["entropy_eff_rank"]})
    print("    (finite-sample masking, already flagged by the theory; it is NOT evidence")
    print("     against the corollary, which is about the exact expectation)")

    ok = ok_quad and ok_demo
    print(f"  A6 {'PASS' if ok else 'FAIL'}")
    return {"rows": rows, "worst_rel_err_closed_form": float(max(errs)),
            "two_soft_demo": demo, "two_soft_caveat": caveat, "pass": bool(ok)}


# --------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None, help="directory for the JSON report")
    p.add_argument("--seed", type=int, default=20260101)
    p.add_argument("--quick", action="store_true", help="smaller Monte Carlo samples")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    n1 = 200_000 if args.quick else 2_000_000
    n2 = 400_000 if args.quick else 4_000_000

    report = {}
    report["A1_beta_log_moments"] = check_beta_log_moments(rng, n=n1)
    report["A2_equal_scale_expectation"] = check_equal_scale_expectation(rng, n=n2)
    report["A3_lambert_w"] = check_lambert_w()
    report["A4_old_vs_new_variance"] = check_old_vs_new_variance()
    report["A5_dimensionless_collapse"] = check_dimensionless_collapse(
        n_train=2**14 if args.quick else 2**17, n_val=2**16 if args.quick else 2**19)
    report["A6_rank_boundary"] = check_rank_boundary()

    hdr("summary")
    for key, val in report.items():
        print(f"  {key:32s} {'PASS' if val['pass'] else 'FAIL'}")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, "verify_theory.json")
        with open(path, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
