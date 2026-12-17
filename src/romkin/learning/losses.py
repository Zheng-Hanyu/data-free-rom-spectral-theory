"""Training objective: potential energy + pairwise isometry penalty.

    L = E_z[ E_pot(f(z)) ] + lambda * E_z[ sum_z' (0.5 * log( rho*sigma*|z-z'|^2 / KE(dq) ))^2 ]

The second term asks the mass-weighted distance between decoded configurations to be
proportional to the latent distance. Because ``KE(dq) = 0.5 dq^T M dq`` and the latent
distance enters squared, the target isometry scale realised by this loss is

    |dq|_M / |dz| = sqrt(2 * rho * sigma)

so the ``sigma`` reported in the paper is not the same number as the ``sigma`` that
appears in the code. All tuning is done against the dimensionless stretch ratio
(median over pairs of exp(-0.5 * factor), target 1) rather than against raw sigma.
"""

import jax
import jax.numpy as jnp

from .decoder import decode

_EPS = 1e-8


def batch_loss(params, z_batch, rho, sigma, lam, system, ext_force, beta=0.0, n_local=0):
    """Returns (loss, stats). ``stats`` holds the quantities used for monitoring.

    ``n_local`` is a static integer: when positive, the local metric regulariser is evaluated
    on that many latent samples and weighted by ``beta``.

    The isometry term is summed over every pair in the batch and divided by the batch size,
    exactly as in the reference implementation, so ``lam`` here is the code's
    ``weight_expand``: relative to a per-pair average the effective weight is ``(B-1) lam``.
    """
    q_batch = jax.vmap(lambda z: decode(params, z, rho))(z_batch)
    energy = jax.vmap(lambda q: system.potential_energy(q, ext_force))(q_batch)

    dq = q_batch[:, None, :] - q_batch[None, :, :]
    ke = 0.5 * jnp.sum(system.mass_free[None, None, :] * dq**2, axis=-1)
    dz2 = jnp.sum((z_batch[:, None, :] - z_batch[None, :, :]) ** 2, axis=-1)

    factor = jnp.log(rho * sigma * dz2 + _EPS) - jnp.log(ke + _EPS)
    repel = (0.5 * factor) ** 2
    B = z_batch.shape[0]
    loss = jnp.mean(energy) + lam * jnp.sum(repel) / B

    off = ~jnp.eye(z_batch.shape[0], dtype=bool)
    stretch = jnp.exp(-0.5 * factor)
    stats = {
        "energy": jnp.mean(energy),
        "energy_p95": jnp.percentile(energy, 95.0),
        "expand": jnp.sum(repel) / B,
        "stretch_median": jnp.nanmedian(jnp.where(off, stretch, jnp.nan)),
        "log_ratio_mean": jnp.mean(jnp.where(off, -factor, 0.0)),
        "inversion": jax.vmap(system.inversion_rate)(q_batch).mean(),
    }
    if n_local > 0:
        local = jnp.mean(jax.vmap(lambda z: local_metric_loss(params, z, rho, system))(z_batch[:n_local]))
        loss = loss + beta * local
        stats["local"] = local
    return loss, stats


def local_metric_loss(params, z, rho, system):
    """|| G/mean_eig(G) - I ||_F^2 / d with G = J^T M J, the pull-back metric of the decoder."""
    J = jax.jacfwd(lambda zz: decode(params, zz, rho))(z)
    G = J.T @ (system.mass_free[:, None] * J)
    d = z.shape[0]
    G = G / (jnp.trace(G) / d + _EPS)
    return jnp.sum((G - jnp.eye(d)) ** 2) / d


def local_metric_spectrum(params, z, rho, system):
    """Eigenvalues of G = J^T M J (ascending), used for the effective-rank analysis."""
    J = jax.jacfwd(lambda zz: decode(params, zz, rho))(z)
    G = J.T @ (system.mass_free[:, None] * J)
    return jnp.linalg.eigvalsh(G)
