"""Build linear modal-analysis baselines as ordinary "models", so the evaluation pipeline can
compare them with the learned subspaces on exactly the same metrics.

A linear decoder with a single layer is `q = base + W z`, so the modal basis is stored as
`W = Phi` and `base = q_eq`, which the existing decoder/evaluator handles unchanged.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import jax.numpy as jnp

from romkin.config import DTYPE  # noqa: E402
from romkin.physics import bistable_bar, cantilever_beam, cloth_ball  # noqa: E402
from romkin.simulation import relax, modal_basis  # noqa: E402
from romkin.learning.trainer import save_params  # noqa: E402

SYSTEMS = {"bistable": bistable_bar, "cantilever": cantilever_beam}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--systems", default="bistable,cantilever")
    p.add_argument("--dims", default="4,8,16,32")
    p.add_argument("--out", default="runs/modal")
    p.add_argument("--cloth-n", type=int, default=33)
    args = p.parse_args()

    for name in args.systems.split(","):
        system = cloth_ball(n=args.cloth_n) if name == "cloth_ball" else SYSTEMS[name]()
        q0 = system.init_state[system.free_idx]
        rng = np.random.default_rng(0)
        q_eq, e_eq, _ = relax(system, q0 + jnp.asarray(rng.normal(size=q0.size) * 1e-3),
                              maxiter=3000)
        max_d = max(int(x) for x in args.dims.split(","))
        phi, mu = modal_basis(system, q_eq, max_d)
        print(f"{name}: equilibrium E={e_eq:.4f}, lowest omega^2 = "
              f"{np.array2string(mu[:6], precision=2)}")

        for d in (int(x) for x in args.dims.split(",")):
            run = os.path.join(args.out, f"{name}_modal_d{d}")
            os.makedirs(run, exist_ok=True)
            params = {"layers": [(jnp.asarray(phi[:, :d], dtype=DTYPE),
                                  jnp.zeros(system.n_free, dtype=DTYPE))],
                      "base": jnp.asarray(q_eq, dtype=DTYPE)}
            cfg = {"system": name, "method": "linear_modal", "schedule": "none",
                   "latent_dim": d, "seed": 0, "lam": None, "sigma": None,
                   "batch_size": 32, "n_layers": 1, "width": 0,
                   "cloth_n": args.cloth_n, "modal_eigs": mu[:d].tolist(),
                   "equilibrium_energy": e_eq}
            save_params(os.path.join(run, "model.npz"), params, 1, cfg)
            with open(os.path.join(run, "config.json"), "w") as fh:
                json.dump(cfg, fh, indent=2)
            print("  wrote", run)


if __name__ == "__main__":
    main()
