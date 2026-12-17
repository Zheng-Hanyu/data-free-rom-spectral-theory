"""Profile one simulation step: where does the time go, full-order against reduced.

Timings use ``block_until_ready`` so JIT compilation and asynchronous dispatch are excluded
from the reported numbers, and each measurement is repeated to report a median and a P95.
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

SYSTEMS = {"bistable": bistable_bar, "cantilever": cantilever_beam}


def timeit(fn, n_warmup=3, n_rep=12):
    for _ in range(n_warmup):
        jax.block_until_ready(fn())
    ts = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    ts = np.asarray(ts)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--system", default=None)
    p.add_argument("--h", type=float, default=0.05)
    p.add_argument("--maxiter", type=int, default=150)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    with open(os.path.join(args.model, "config.json")) as fh:
        cfg = json.load(fh)
    name = args.system or cfg["system"]
    system = cloth_ball(n=cfg.get("cloth_n", 33)) if name == "cloth_ball" else SYSTEMS[name]()
    params = load_params(os.path.join(args.model, "model.npz"), cfg["n_layers"])
    d = cfg["latent_dim"]
    q0 = system.init_state[system.free_idx]
    f = system.zero_force
    z0 = jnp.zeros(d)

    res = {"model": args.model, "system": name, "n_free": system.n_free, "d": d,
           "maxiter": args.maxiter, "h": args.h}

    res["decoder"] = timeit(lambda: decode(params, z0, 1.0))
    res["energy"] = timeit(lambda: system.potential_energy(q0, f))
    gfn = jax.jit(jax.grad(lambda q: system.potential_energy(q, f)))
    res["energy_grad"] = timeit(lambda: gfn(q0))
    jfn = jax.jit(jax.jacfwd(lambda z: decode(params, z, 1.0)))
    res["jacobian"] = timeit(lambda: jfn(z0))

    full_step = make_stepper(system, identity_decode, h=args.h, maxiter=args.maxiter)
    red_step = make_stepper(system, lambda z: decode(params, z, 1.0), h=args.h,
                            maxiter=args.maxiter)
    z_fit = jnp.zeros(d)
    res["step_full"] = timeit(lambda: full_step(q0, q0, q0, q0, f), n_warmup=2, n_rep=6)
    res["step_reduced"] = timeit(lambda: red_step(z_fit, z_fit, q0, q0, f), n_warmup=2, n_rep=6)
    res["speedup"] = res["step_full"][0] / max(res["step_reduced"][0], 1e-12)

    # L-BFGS iteration counts: the reduced problem is d-dimensional, so it should need fewer
    _, _, st_f, it_f = full_step(q0, q0, q0, q0, f)
    _, _, st_r, it_r = red_step(z_fit, z_fit, q0, q0, f)
    res["iters_full"] = int(it_f)
    res["iters_reduced"] = int(it_r)
    res["status_full"] = int(st_f)
    res["status_reduced"] = int(st_r)

    out = args.out or os.path.join(args.model, "profile.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2)
    for k, v in res.items():
        if isinstance(v, tuple):
            print(f"{k:14s} median {v[0]*1e3:9.3f} ms   p95 {v[1]*1e3:9.3f} ms")
        elif isinstance(v, float):
            print(f"{k:14s} {v:.3f}")
        else:
            print(f"{k:14s} {v}")


if __name__ == "__main__":
    main()
