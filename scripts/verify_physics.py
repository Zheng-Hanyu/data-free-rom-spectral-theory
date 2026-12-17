"""Numerical verification of the physical systems.

Run with ROMKIN_X64=1 so the finite-difference checks are meaningful.
"""

import os
import sys

os.environ.setdefault("ROMKIN_X64", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import jax
import jax.numpy as jnp

from romkin.physics import bistable_bar, cantilever_beam, cloth_ball
from romkin.physics.analytic import QuadraticSystem


def fd_gradient_error(system, q, eps=1e-6, n_probe=8, seed=0):
    """Relative error between the autodiff gradient and central differences."""
    q = jnp.asarray(q)
    g = np.asarray(jax.grad(lambda qq: system.potential_energy(qq))(q))
    rng = np.random.default_rng(seed)
    idx = rng.choice(q.size, size=min(n_probe, q.size), replace=False)
    worst = 0.0
    for i in idx:
        step = np.zeros(q.size)
        step[i] = eps
        fd = (float(system.potential_energy(q + step)) - float(system.potential_energy(q - step))) / (2 * eps)
        worst = max(worst, abs(fd - g[i]) / max(1.0, abs(g[i])))
    return worst


def fd_hessian_error(system, q, eps=1e-5, n_probe=4, seed=0):
    """Relative error between the autodiff Hessian and central differences of the gradient."""
    q = jnp.asarray(q)
    H = np.asarray(jax.hessian(lambda qq: system.potential_energy(qq))(q))
    grad = jax.grad(lambda qq: system.potential_energy(qq))
    rng = np.random.default_rng(seed)
    idx = rng.choice(q.size, size=min(n_probe, q.size), replace=False)
    worst = 0.0
    for i in idx:
        step = np.zeros(q.size)
        step[i] = eps
        col = (np.asarray(grad(q + step)) - np.asarray(grad(q - step))) / (2 * eps)
        worst = max(worst, np.max(np.abs(col - H[:, i])) / max(1.0, np.max(np.abs(H[:, i]))))
    return worst


def main():
    systems = [
        ("quadratic", QuadraticSystem([1.0, 2.0, 3.0, 10.0, 20.0, 100.0])),
        ("bistable", bistable_bar()),
        ("cantilever", cantilever_beam()),
        ("cloth_ball", cloth_ball(n=13)),
    ]
    ok = True
    for name, s in systems:
        q0 = s.init_state[s.free_idx]
        e0 = float(s.potential_energy(q0))
        ge = fd_gradient_error(s, q0)
        he = fd_hessian_error(s, q0) if s.n_free <= 2000 else float("nan")
        print(f"{name:12s} n_free={s.n_free:6d}  E(seed)={e0: .6e}  "
              f"grad_err={ge:.2e}  hess_err={he:.2e}  inv={float(s.inversion_rate(q0)):.3f}")
        ok &= ge < 1e-5
    print("\nALL GRADIENT CHECKS PASSED" if ok else "\nGRADIENT CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
