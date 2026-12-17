"""Fair timing benchmark: full-order against reduced-order integration.

Both integrators are driven by the same external-force schedule along the same trajectory,
and the reduced model is started from the latent point that best matches the full-order
state, so the comparison isolates the cost of the subspace integration itself.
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
from romkin.simulation import make_stepper, identity_decode  # noqa: E402
from romkin.simulation.lbfgs import lbfgs  # noqa: E402

SYSTEMS = {"bistable": bistable_bar, "cantilever": cantilever_beam}


def fit_latent(params, system, q_target, n_init=8, seed=0, maxiter=200):
    mass = system.mass_free
    d = params["layers"][0][0].shape[1]

    def obj(z):
        return 0.5 * jnp.sum(mass * (decode(params, z, 1.0) - q_target) ** 2)

    inits = jax.random.normal(jax.random.PRNGKey(seed), (n_init, d))
    fits = jax.vmap(lambda z0: lbfgs(obj, z0, maxiter=maxiter)[0])(inits)
    return fits[jnp.argmin(jax.vmap(obj)(fits))]


def forces_for(system, q0, n_steps, force_scale, seed=7):
    rng = np.random.default_rng(seed)
    grad0 = np.asarray(jax.grad(lambda q: system.potential_energy(q))(q0))
    mag = force_scale * float(np.median(np.abs(grad0)))
    free_idx = np.asarray(system.free_idx)
    out = []
    for _ in range(n_steps):
        f = np.zeros(system.n_full)
        pick = rng.choice(system.n_free, size=min(8, system.n_free), replace=False)
        f[free_idx[pick]] = rng.normal(size=pick.size) * mag
        out.append(jnp.asarray(f))
    return out


def rollout(stepper, z, q_t, q_tm1, forces, warmup=3):
    # warm up so JIT compilation is not counted in the timings
    for f in forces[:warmup]:
        z, q_new, _, _ = stepper(z, z, q_t, q_tm1, f)
        q_tm1, q_t = q_t, q_new
    ts, its, qs = [], [], []
    for f in forces:
        t0 = time.perf_counter()
        z, q_new, _, it = stepper(z, z, q_t, q_tm1, f)
        jax.block_until_ready(q_new)
        ts.append(time.perf_counter() - t0)
        its.append(int(it))
        q_tm1, q_t = q_t, q_new
        qs.append(q_t)
    return np.asarray(ts), np.asarray(its), qs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--n-steps", type=int, default=40)
    p.add_argument("--settle", type=int, default=40)
    p.add_argument("--maxiter", type=int, default=150)
    p.add_argument("--h", type=float, default=0.05)
    p.add_argument("--force-scale", type=float, default=0.5)
    p.add_argument("--out", default="runs/benchmark.json")
    args = p.parse_args()

    results = {}
    for run in args.models:
        with open(os.path.join(run, "config.json")) as fh:
            cfg = json.load(fh)
        name = cfg["system"]
        system = cloth_ball(n=cfg.get("cloth_n", 33)) if name == "cloth_ball" \
            else SYSTEMS[name]()
        params = load_params(os.path.join(run, "model.npz"), cfg["n_layers"])
        d = cfg["latent_dim"]
        q0 = system.init_state[system.free_idx]
        forces = forces_for(system, q0, args.n_steps, args.force_scale)

        full = make_stepper(system, identity_decode, h=args.h, maxiter=args.maxiter)
        red = make_stepper(system, lambda z: decode(params, z, 1.0), h=args.h,
                           maxiter=args.maxiter)

        # settle the full-order state so the trajectory starts near equilibrium
        zero = jnp.zeros(system.n_full)
        q_t, q_tm1 = q0, q0
        for _ in range(args.settle):
            _, q_new, _, _ = full(q_t, q_tm1, q_t, q_tm1, zero)
            q_tm1, q_t = q_t, q_new

        e_settle = float(system.potential_energy(q_t))
        tf, itf, qf = rollout(full, q_t, q_t, q_tm1, forces)
        z0 = fit_latent(params, system, q_t)
        tr, itr, qr = rollout(red, z0, q_t, q_tm1, forces)

        err = float(np.sqrt(np.mean([
            float(jnp.sum(system.mass_free * (a - b) ** 2)) for a, b in zip(qf, qr)])))
        key = os.path.basename(run)
        results[key] = {
            "system": name, "d": d, "sigma_dnorm": cfg.get("sigma_dnorm", 0),
            "settle_energy": e_settle,
            "full_ms_median": float(np.median(tf) * 1e3),
            "full_ms_p95": float(np.percentile(tf, 95) * 1e3),
            "full_iters": float(np.mean(itf)),
            "reduced_ms_median": float(np.median(tr) * 1e3),
            "reduced_ms_p95": float(np.percentile(tr, 95) * 1e3),
            "reduced_iters": float(np.mean(itr)),
            "speedup": float(np.median(tf) / max(np.median(tr), 1e-12)),
            "traj_mass_rms": err,
        }
        r = results[key]
        print(f"{key[:40]:42s} d={d:>2} E*={e_settle:+.4f} full {r['full_ms_median']:7.1f} ms "
              f"(it {r['full_iters']:5.1f}) | reduced {r['reduced_ms_median']:7.1f} ms "
              f"(it {r['reduced_iters']:5.1f}) | {r['speedup']:5.2f}x | "
              f"traj err {r['traj_mass_rms']:.4f}")

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
