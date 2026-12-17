"""Analytic test system used to verify the training machinery against closed-form results."""

import numpy as np
import jax.numpy as jnp

from ..config import DTYPE
from .base import System


class QuadraticSystem(System):
    """E(q) = 0.5 q^T K q with diagonal K and no fixed entries.

    The minimiser is q = 0 and the Hessian is K everywhere, so the optimal linear subspace
    predicted by Proposition 3.1 of the paper is known in closed form: the d generalised
    eigenvectors of (M, K) with the smallest eigenvalues, scaled to satisfy A^T M A = s^2 I.
    """

    def __init__(self, k_diag, mass=None, name="quadratic"):
        k_diag = np.asarray(k_diag, dtype=np.float64)
        n = k_diag.size
        if mass is None:
            mass = np.ones(n)
        self.dim = 1
        self.n_v = n
        self.K = jnp.asarray(k_diag, dtype=DTYPE)
        super().__init__(np.zeros(n), np.zeros(n, dtype=bool), np.asarray(mass, dtype=np.float64), name)

    def energy_full(self, x, ext_force):
        return 0.5 * jnp.sum(self.K * x**2) - jnp.sum(ext_force * x)

    def hessian(self):
        return np.asarray(self.K, dtype=np.float64)

    def inversion_rate(self, q):
        return jnp.asarray(0.0, dtype=DTYPE)

    def positions(self, q):
        return q[:, None]

    def rest_positions(self):
        return jnp.zeros((self.n_v, 1), dtype=DTYPE)


# Three stiffness spectra designed to separate the candidate mechanisms. The eigenvalues of
# K are the squared modal frequencies of the quadratic energy E(q) = 0.5 q^T K q.
SPECTRA = {
    # every direction costs the same, so nothing favours a low-rank solution
    "uniform": np.ones(8),
    # three soft directions and five very stiff ones
    "three_soft": np.array([1.0, 1.0, 1.0, 100.0, 100.0, 100.0, 100.0, 100.0]),
    # a gradually stiffening spectrum, so the optimal allocation is a smooth trade-off
    "geometric": 2.0 ** np.arange(8),
}


def spectrum_system(kind, mass=None, name=None):
    """Quadratic system with a prescribed stiffness spectrum."""
    return QuadraticSystem(SPECTRA[kind], mass=mass, name=name or kind)
