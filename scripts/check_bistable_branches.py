"""Reproduction check: does the learned subspace contain both stable states of the bistable bar?

The fraction of latent samples falling into each branch depends on the sampling distribution,
so the meaningful test is whether both equilibria can be *expressed*: project each equilibrium
onto the subspace and report the relative mass-weighted error.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import jax
import jax.numpy as jnp

from romkin.physics import bistable_bar  # noqa: E402
from romkin.learning import load_params, decode  # noqa: E402
from romkin.simulation import relax  # noqa: E402
from romkin.simulation.lbfgs import lbfgs  # noqa: E402


def equilibrium(system, sign, seed=0):
    """Relax from the seed with a small push in +y or -y to select the buckled branch."""
    q0 = system.init_state[system.free_idx]
    rest = np.asarray(system.rest_positions())
    push = np.zeros_like(np.asarray(q0))
    push[1::2] = sign * 0.02                      # y components
    q, e, _ = relax(system, q0 + jnp.asarray(push), maxiter=4000)
    return q, float(e)


def project(params, system, q_target, n_init=16, seed=0, maxiter=300):
    mass = system.mass_free
    d = params["layers"][0][0].shape[1]

    def obj(z):
        return 0.5 * jnp.sum(mass * (decode(params, z, 1.0) - q_target) ** 2)

    inits = jax.random.normal(jax.random.PRNGKey(seed), (n_init, d))
    fits = jax.vmap(lambda z0: lbfgs(obj, z0, maxiter=maxiter)[0])(inits)
    best = jnp.min(jax.vmap(obj)(fits))
    return float(jnp.sqrt(2.0 * best))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", default="runs/bistable_branches.json")
    args = p.parse_args()

    system = bistable_bar()
    q_seed = system.init_state[system.free_idx]
    rest = q_seed
    up, e_up = equilibrium(system, +1)
    down, e_down = equilibrium(system, -1)
    denom_up = float(jnp.sqrt(jnp.sum(system.mass_free * (up - rest) ** 2)))
    denom_dn = float(jnp.sqrt(jnp.sum(system.mass_free * (down - rest) ** 2)))
    print(f"equilibria: E_up={e_up:.4f}  E_down={e_down:.4f}  "
          f"|up-rest|_M={denom_up:.4f}  |down-rest|_M={denom_dn:.4f}")

    out = {}
    for run in args.models:
        cfg = json.load(open(os.path.join(run, "config.json")))
        params = load_params(os.path.join(run, "model.npz"), cfg["n_layers"])
        e_u = project(params, system, up)
        e_d = project(params, system, down)
        out[os.path.basename(run)] = {
            "d": cfg["latent_dim"], "sigma_dnorm": cfg.get("sigma_dnorm", 0),
            "err_up": e_u, "err_down": e_d,
            "rel_up": e_u / max(denom_up, 1e-12), "rel_down": e_d / max(denom_dn, 1e-12),
        }
        r = out[os.path.basename(run)]
        print(f"{os.path.basename(run)[:46]:48s} d={r['d']:>2}  "
              f"上支 {r['rel_up']*100:6.2f}%  下支 {r['rel_down']*100:6.2f}%")
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
