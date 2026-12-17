"""Evaluate a trained subspace model.

Static metrics (energy, isometry stretch, effective rank, origin spectrum, projection error
against full-order reference states) and dynamic metrics (trajectory error against the
full-order simulator, wall-clock per step).
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import jax
import jax.numpy as jnp

from romkin.physics import bistable_bar, cantilever_beam, cloth_ball  # noqa: E402
from romkin.learning import load_params, decode  # noqa: E402
from romkin.simulation import make_stepper, identity_decode, relax  # noqa: E402
from romkin.simulation.lbfgs import lbfgs  # noqa: E402
from romkin.evaluation import (sample_latents, energy_stats, stretch_stats,  # noqa: E402
                               metric_spectrum, projection_error, trajectory_error)
from romkin.evaluation.metrics import origin_spectrum, modal_overlap  # noqa: E402

SYSTEMS = {"bistable": bistable_bar, "cantilever": cantilever_beam, "cloth_ball": cloth_ball}


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def build_system(cfg, run=None):
    if cfg["system"] == "cloth_ball":
        n = cfg.get("cloth_n")
        if n is None and run is not None:
            # runs trained before cloth_n was recorded in config.json still have it in args.json
            args_p = os.path.join(run, "args.json")
            if os.path.exists(args_p):
                n = json.load(open(args_p)).get("cloth_n")
        return cloth_ball(n=n or 25)
    return SYSTEMS[cfg["system"]]()


def full_order_reference(system, n_states, h, seed, force_scale, maxiter, settle=40):
    """Independent test states produced by the full-order simulator (evaluation only).

    The simulation first runs without external forces so the body reaches its gravity
    equilibrium; otherwise the sampled states sit within a hair of the seed configuration and
    the *relative* projection error becomes meaningless.
    """
    rng = np.random.default_rng(seed)
    q0 = system.init_state[system.free_idx]
    grad0 = np.asarray(jax.grad(lambda q: system.potential_energy(q))(q0))
    mag = force_scale * float(np.median(np.abs(grad0)))
    step = make_stepper(system, identity_decode, h=h, maxiter=maxiter)
    q_t, q_tm1 = q0, q0
    zero = jnp.zeros(system.n_full)
    for _ in range(settle):
        _, q_new, _, _ = step(q_t, q_tm1, q_t, q_tm1, zero)
        q_tm1, q_t = q_t, q_new
    free_idx = np.asarray(system.free_idx)
    states = []
    for _ in range(n_states):
        f = np.zeros(system.n_full)
        pick = rng.choice(system.n_free, size=min(8, system.n_free), replace=False)
        f[free_idx[pick]] = rng.normal(size=pick.size) * mag
        _, q_new, _, _ = step(q_t, q_tm1, q_t, q_tm1, jnp.asarray(f))
        q_tm1, q_t = q_t, q_new
        states.append(q_new)
    return jnp.stack(states)


def fit_latent(params, system, q_target, rho=1.0, n_init=8, seed=0, maxiter=200):
    """Latent coordinates whose decoded configuration is closest to ``q_target``."""
    from romkin.simulation.lbfgs import lbfgs

    mass = system.mass_free
    d = params["layers"][0][0].shape[1]

    def obj(z):
        return 0.5 * jnp.sum(mass * (decode(params, z, rho) - q_target) ** 2)

    inits = jax.random.normal(jax.random.PRNGKey(seed), (n_init, d))
    fits = jax.vmap(lambda z0: lbfgs(obj, z0, maxiter=maxiter)[0])(inits)
    vals = jax.vmap(obj)(fits)
    return fits[jnp.argmin(vals)]


def dynamics(system, params, h, n_steps, force_scale, maxiter, seed=7):
    """Run the full-order and the reduced simulation under the same forcing schedule."""
    rng = np.random.default_rng(seed)
    q0 = system.init_state[system.free_idx]
    grad0 = np.asarray(jax.grad(lambda q: system.potential_energy(q))(q0))
    mag = force_scale * float(np.median(np.abs(grad0)))
    free_idx = np.asarray(system.free_idx)
    forces = []
    for _ in range(n_steps):
        f = np.zeros(system.n_full)
        pick = rng.choice(system.n_free, size=min(8, system.n_free), replace=False)
        f[free_idx[pick]] = rng.normal(size=pick.size) * mag
        forces.append(jnp.asarray(f))

    full_step = make_stepper(system, identity_decode, h=h, maxiter=maxiter)
    red_step = make_stepper(system, lambda z: decode(params, z, 1.0), h=h, maxiter=maxiter)

    q_t, q_tm1 = q0, q0
    full = [q0]
    t0 = time.time()
    for f in forces:
        _, q_new, _, _ = full_step(q_t, q_tm1, q_t, q_tm1, f)
        q_tm1, q_t = q_t, q_new
        full.append(q_t)
    t_full = (time.time() - t0) / n_steps

    z_t = fit_latent(params, system, q0)
    z_tm1 = z_t
    q_t, q_tm1 = q0, q0
    red = [q0]
    t0 = time.time()
    for f in forces:
        z_t, q_new, _, _ = red_step(z_t, z_tm1, q_t, q_tm1, f)
        z_tm1, q_tm1, q_t = z_t, q_t, q_new
        red.append(q_t)
    t_red = (time.time() - t0) / n_steps

    return trajectory_error(red, full, system), {"step_time_full": t_full, "step_time_reduced": t_red}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="run directory containing model.npz")
    p.add_argument("--out", default=None)
    p.add_argument("--n-eval", type=int, default=256)
    p.add_argument("--n-ref", type=int, default=24)
    p.add_argument("--n-steps", type=int, default=60)
    p.add_argument("--h", type=float, default=0.05)
    p.add_argument("--maxiter", type=int, default=200)
    p.add_argument("--force-scale", type=float, default=0.5)
    p.add_argument("--n-modes", type=int, default=0,
                   help="compute the overlap with the lowest physical modes")
    args = p.parse_args()

    with open(os.path.join(args.model, "config.json")) as fh:
        cfg = json.load(fh)
    system = build_system(cfg, args.model)
    params = load_params(os.path.join(args.model, "model.npz"), cfg["n_layers"])
    d = cfg["latent_dim"]

    z = sample_latents(args.n_eval, d, seed=cfg["eval_seed"])
    res = {"model": args.model, "system": cfg["system"], "latent_dim": d,
           "method": cfg.get("sampling", "uniform"), "schedule": cfg.get("schedule", "linear")}
    res.update(energy_stats(params, system, z))
    res.update(stretch_stats(params, system, z, 1.0, cfg["sigma"]))
    spec = metric_spectrum(params, system, z[:64])
    res.update({k: v for k, v in spec.items() if k != "spectrum"})
    res["spectrum"] = spec["spectrum"].mean(axis=0).tolist()
    orig = origin_spectrum(params, system)
    res["origin_eig_metric"] = orig["origin_eig_metric"].tolist()
    res["origin_eig_gram"] = orig["origin_eig_gram"].tolist()

    if args.n_modes > 0:
        rng = np.random.default_rng(0)
        q0 = system.init_state[system.free_idx]
        q_eq, _, _ = relax(system, q0 + jnp.asarray(rng.normal(size=q0.size) * 1e-3), maxiter=2000)
        mo = modal_overlap(params, system, q_eq, n_modes=args.n_modes)
        res["modal_capture"] = mo["modal_capture"]
        res["modal_capture_min"] = mo["modal_capture_min"]
        res["modal_cos_mean"] = np.mean(mo["modal_cos"], axis=0).tolist()
        res["modal_eigs"] = mo["modal_eigs"]

    if args.n_ref > 0:
        refs = full_order_reference(system, args.n_ref, args.h, 123, args.force_scale, args.maxiter)
        res.update(projection_error(params, system, refs))
        # the mean is dominated by the occasional unreachable reference state, so the median
        # and the per-state values are reported as well
        mass = system.mass_free
        rest = system.init_state[system.free_idx]
        d = cfg["latent_dim"]
        per = []
        for i in range(refs.shape[0]):
            def obj(z, target=refs[i]):
                return 0.5 * jnp.sum(mass * (decode(params, z, 1.0) - target) ** 2)
            inits = jax.random.normal(jax.random.PRNGKey(i), (16, d))
            fits = jax.vmap(lambda z0: lbfgs(obj, z0, maxiter=300)[0])(inits)
            err = float(jnp.sqrt(2.0 * jnp.min(jax.vmap(obj)(fits))))
            den = float(jnp.sqrt(jnp.sum(mass * (refs[i] - rest) ** 2)))
            per.append(err / max(den, 1e-12))
        res["proj_rel_median"] = float(np.median(per))
        res["proj_rel_per_state"] = per

    if args.n_steps > 0:
        terr, times = dynamics(system, params, args.h, args.n_steps, args.force_scale, args.maxiter)
        res.update(terr)
        res.update(times)

    out = args.out or os.path.join(args.model, "eval.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2, default=_json_default)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (list, np.ndarray))},
                     indent=2, default=_json_default))


if __name__ == "__main__":
    main()
