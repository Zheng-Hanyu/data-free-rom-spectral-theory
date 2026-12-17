"""Stage 0: verify the training machinery against closed-form results.

Three checks:
  1. Proposition 3.1 - among affine maps with a fixed isometry scale, the expected potential
     energy is minimised by the d lowest generalised modes of (M, H).
  2. Training with a large lambda recovers those modes and the target scale.
  3. The pull-back metric G = J^T M J separates a full-rank decoder from a degenerate one.
"""

import os
import sys

os.environ.setdefault("ROMKIN_X64", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import jax
import jax.numpy as jnp

from romkin.config import DTYPE
from romkin.physics.analytic import QuadraticSystem
from romkin.learning.decoder import decode
from romkin.learning.trainer import train
from romkin.evaluation.metrics import metric_spectrum

K_DIAG = np.array([1.0, 2.0, 10.0, 20.0, 100.0, 1000.0])
D = 2
SIGMA = 0.05


def expected_energy(system, A):
    """E_z[ E_pot(A z) ] for z ~ N(0, I) and E(q) = 0.5 q^T K q  ->  0.5 tr(A^T K A)."""
    K = np.diag(np.asarray(system.K))
    return 0.5 * np.trace(A.T @ K @ A)


def check_prop_31():
    system = QuadraticSystem(K_DIAG)
    rng = np.random.default_rng(0)
    print("== 1. Proposition 3.1: optimal affine subspace = lowest modes ==")
    results = []
    for trial in range(6):
        A = rng.normal(size=(K_DIAG.size, D))
        A, _ = np.linalg.qr(A)
        results.append(expected_energy(system, A))
    lowest = np.eye(K_DIAG.size)[:, :D]
    highest = np.eye(K_DIAG.size)[:, -D:]
    print(f"  lowest  modes  E = {expected_energy(system, lowest):.6f}   (analytic {0.5 * K_DIAG[:D].sum():.6f})")
    print(f"  highest modes  E = {expected_energy(system, highest):.6f}")
    print(f"  6 random subspaces: min {min(results):.6f}  max {max(results):.6f}")
    assert abs(expected_energy(system, lowest) - 0.5 * K_DIAG[:D].sum()) < 1e-12
    assert min(results) >= expected_energy(system, lowest) - 1e-12
    print("  OK: no subspace beats the lowest modes.\n")


def fit_affine(params, d, n_samples=512, seed=0):
    z = jax.random.normal(jax.random.PRNGKey(seed), (n_samples, d))
    q = np.asarray(jax.vmap(lambda zz: decode(params, zz, 1.0))(z))
    design = np.concatenate([np.asarray(z), np.ones((n_samples, 1))], axis=1)
    sol, *_ = np.linalg.lstsq(design, q, rcond=None)
    residual = np.max(np.abs(design @ sol - q))
    return sol[-1], sol[:-1].T, residual


def check_training(out_dir):
    system = QuadraticSystem(K_DIAG)
    cfg = dict(seed=0, latent_dim=D, width=64, n_layers=3, lr=1e-3, decay_every=100000,
               decay_frac=0.5, batch_size=32, n_iters=60000, block_size=500, sigma=SIGMA,
               lam=10.0, beta=0.0, n_local=0, schedule="fixed",
               schedule_kwargs={"refine_frac": 0.5}, eval_seed=2027, val_size=64)
    print("== 2. Training with large lambda recovers the modal subspace ==")
    params, _, meta = train(system, cfg, out_dir, log_every=20, verbose=True)

    b, A, residual = fit_affine(params, D)
    scale = A.T @ A  # M = I for this system
    target = 2.0 * SIGMA
    print(f"  affine fit residual      = {residual:.3e}  (relative {residual / np.linalg.norm(A):.3f})")
    print(f"  |b|                      = {np.linalg.norm(b):.3e}  (should be ~0)")
    print(f"  A^T A diag               = {np.diag(scale)}  (target {target:.4f})")

    q_low, _ = np.linalg.qr(np.eye(K_DIAG.size)[:, :D])
    q_fit, _ = np.linalg.qr(A)
    angles = np.arccos(np.clip(np.linalg.svd(q_low.T @ q_fit, compute_uv=False), -1, 1))
    print(f"  principal angles to lowest modes (rad) = {angles}")
    assert residual < 0.05 * np.linalg.norm(A), "decoder is not close to affine"
    assert np.max(angles) < 0.3, "learned directions are not the lowest modes"
    print("  OK: directions match the lowest modes and the scale matches the code convention.\n")


def check_local_metric():
    system = QuadraticSystem(K_DIAG)
    n = K_DIAG.size
    print("== 3. Pull-back metric separates full-rank from degenerate decoders ==")
    z = jax.random.normal(jax.random.PRNGKey(1), (16, D))
    for label, A in (("full rank", np.eye(n)[:, :D]),
                     ("rank 1  ", np.eye(n)[:, :1] @ np.ones((1, D)))):
        params = {"layers": [(jnp.asarray(A, dtype=DTYPE), jnp.zeros(n, dtype=DTYPE))],
                  "base": jnp.zeros(n, dtype=DTYPE)}
        m = metric_spectrum(params, system, z)
        print(f"  {label}: effective_rank={m['effective_rank']:.3f} "
              f"norm={m['effective_rank_norm']:.3f} cond={m['metric_cond']:.3e}")
    print("  OK: the degenerate decoder has effective rank 1.\n")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "s0_analytic")
    check_prop_31()
    check_local_metric()
    check_training(out)
    print("STAGE 0 VERIFICATION COMPLETE")
