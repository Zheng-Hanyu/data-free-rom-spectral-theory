"""Linear modal analysis baseline (the classical reduced-order method the paper generalises)."""

import numpy as np
import scipy.linalg
import jax

from ..config import DTYPE
import jax.numpy as jnp

from .lbfgs import lbfgs


def relax(system, q0, ext_force=None, maxiter=2000):
    """Minimise the potential energy starting from q0. Returns (q, energy, status)."""
    ef = system.zero_force if ext_force is None else ext_force
    q, f, _, status, _ = lbfgs(lambda qq: system.potential_energy(qq, ef), q0, maxiter=maxiter, m=20)
    return q, float(f), int(status)


def hessian(system, q, ext_force=None, chunk=512):
    """Dense Hessian of the potential energy, assembled from Hessian-vector products."""
    ef = system.zero_force if ext_force is None else ext_force
    grad = jax.grad(lambda qq: system.potential_energy(qq, ef))
    eye = np.eye(q.size, dtype=np.float64)
    cols = []
    for i in range(0, q.size, chunk):
        blk = jnp.asarray(eye[i:i + chunk])
        hv = jax.vmap(lambda v: jax.jvp(grad, (q,), (v,))[1])(blk)
        cols.append(np.asarray(hv, dtype=np.float64))
    return np.concatenate(cols, axis=0)


def modal_basis(system, q_eq, d, ext_force=None):
    """The d lowest modes of H phi = mu M phi at the equilibrium q_eq. Returns (Phi, mu)."""
    H = hessian(system, q_eq, ext_force)
    H = 0.5 * (H + H.T)
    M = np.asarray(system.mass_free, dtype=np.float64)
    mu, phi = scipy.linalg.eigh(H, np.diag(M))
    return phi[:, :d], mu[:d]


def make_linear_decode(q_eq, phi):
    """decode(z) = q_eq + Phi z, the linear subspace used by the modal baseline."""
    q_eq = jnp.asarray(q_eq, dtype=DTYPE)
    phi = jnp.asarray(phi, dtype=DTYPE)

    def decode(z):
        return q_eq + phi @ z

    return decode
