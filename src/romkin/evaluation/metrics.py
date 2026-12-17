"""Quantitative evaluation of a learned subspace.

The paper reports no reconstruction error, trajectory error or speed-up table, so all of
these metrics are defined here and used to compare methods.
"""

import numpy as np
import jax
import jax.numpy as jnp

from ..learning.decoder import decode
from ..simulation.lbfgs import lbfgs


def sample_latents(n, d, seed=2027):
    return jax.random.normal(jax.random.PRNGKey(seed), (n, d))


def energy_stats(params, system, z, rho=1.0, ext_force=None):
    ef = system.zero_force if ext_force is None else ext_force
    q = jax.vmap(lambda zz: decode(params, zz, rho))(z)
    E = jax.vmap(lambda qq: system.potential_energy(qq, ef))(q)
    inv = jax.vmap(system.inversion_rate)(q)
    return {
        "energy_mean": float(jnp.mean(E)),
        "energy_median": float(jnp.median(E)),
        "energy_p95": float(jnp.percentile(E, 95.0)),
        "inversion": float(jnp.mean(inv)),
    }


def stretch_stats(params, system, z, rho, sigma):
    """Distribution of |dq|_M / (sqrt(2 rho sigma) |dz|); 1 means the isometry target is met."""
    q = jax.vmap(lambda zz: decode(params, zz, rho))(z)
    dq = q[:, None, :] - q[None, :, :]
    ke = 0.5 * jnp.sum(system.mass_free[None, None, :] * dq**2, axis=-1)
    dz2 = jnp.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
    ratio = jnp.sqrt(ke / jnp.maximum(dz2, 1e-12)) / jnp.sqrt(2.0 * rho * sigma)
    off = jnp.where(~jnp.eye(z.shape[0], dtype=bool), ratio, jnp.nan)
    return {
        "stretch_median": float(jnp.nanmedian(off)),
        "stretch_p05": float(jnp.nanpercentile(off, 5.0)),
        "stretch_p95": float(jnp.nanpercentile(off, 95.0)),
    }


def _pullback(params, system, z, rho):
    J = jax.jacfwd(lambda zz: decode(params, zz, rho))(z)
    return J.T @ (system.mass_free[:, None] * J)


def metric_matrices(params, system, z, rho=1.0):
    """G(z) = J(z)^T M J(z) for every latent sample, shape (S, d, d)."""
    return jax.vmap(lambda zz: _pullback(params, system, zz, rho))(z)


def _eff_rank(eigs):
    """Effective rank exp(-sum p log p). Eigenvalues are clamped because round-off can make
    the smallest ones slightly negative, which would otherwise poison the logarithm."""
    e = jnp.maximum(eigs, 0.0)
    p = e / jnp.maximum(jnp.sum(e), 1e-30)
    return jnp.exp(-jnp.sum(jnp.where(p > 0.0, p * jnp.log(jnp.maximum(p, 1e-300)), 0.0), axis=-1))


def metric_spectrum(params, system, z, rho=1.0):
    """Spectrum of the pull-back metric and two different effective ranks.

    ``effective_rank`` averages the pointwise effective rank over latent samples, while
    ``effective_rank_of_mean`` takes the effective rank of the mean metric matrix. The two
    are not interchangeable: a subspace can be rank-deficient at every point and still have
    a well-conditioned mean metric.
    """
    G = metric_matrices(params, system, z, rho)
    spec = np.asarray(jax.vmap(jnp.linalg.eigvalsh)(G))
    point = np.asarray(jax.vmap(_eff_rank)(jnp.asarray(spec)))
    mean_spec = np.linalg.eigvalsh(np.asarray(G).mean(axis=0))
    return {
        "spectrum": spec,
        "effective_rank": float(np.mean(point)),
        "effective_rank_pointwise_std": float(np.std(point)),
        "effective_rank_of_mean": float(_eff_rank(jnp.asarray(mean_spec))),
        "effective_rank_norm": float(np.mean(point)) / z.shape[1],
        "metric_trace": float(np.mean(np.sum(spec, axis=1))),
        "metric_min_eig": float(np.mean(spec[:, 0])),
        "metric_cond": float(np.mean(spec[:, -1] / np.maximum(spec[:, 0], 1e-30))),
        "mean_metric_spectrum": mean_spec,
    }


def projection_error(params, system, refs, rho=1.0, n_init=8, seed=0, maxiter=200):
    """Fit reference states with f(z) and report the relative mass-weighted error.

    Reference states come from the full-order simulator and are used for evaluation only;
    they never take part in training, so the data-free setting is preserved.
    """
    mass = system.mass_free
    rest = system.init_state[system.free_idx]
    latent_dim = params["layers"][0][0].shape[1]
    refs = jnp.asarray(refs)

    def fit(ref, key):
        inits = jax.random.normal(key, (n_init, latent_dim))

        def obj(z):
            return 0.5 * jnp.sum(mass * (decode(params, z, rho) - ref) ** 2)

        fit_one = lambda z0: lbfgs(obj, z0, maxiter=maxiter)[1]
        fs = jax.vmap(fit_one)(inits)
        return jnp.min(fs)

    keys = jax.random.split(jax.random.PRNGKey(seed), refs.shape[0])
    best = jax.vmap(fit)(refs, keys)
    err = jnp.sqrt(2.0 * best)
    denom = jnp.sqrt(jnp.sum(mass * (refs - rest[None, :]) ** 2, axis=1))
    return {
        "proj_abs": float(jnp.mean(err)),
        "proj_rel": float(jnp.mean(err / (denom + 1e-12))),
        "proj_rel_p95": float(jnp.percentile(err / (denom + 1e-12), 95.0)),
    }


def origin_spectrum(params, system, rho=1.0):
    """Neural Modes' mode-collapse test, evaluated at the origin of latent space.

    Returns the eigenvalues of J^T J (the Euclidean version used by Neural Modes) and of
    J^T M J (the mass-weighted version consistent with the paper's |.|_M metric).
    """
    d = params["layers"][0][0].shape[1]
    J = np.asarray(jax.jacfwd(lambda zz: decode(params, zz, rho))(jnp.zeros(d)))
    M = np.asarray(system.mass_free)
    return {
        "origin_eig_gram": np.linalg.eigvalsh(J.T @ J),
        "origin_eig_metric": np.linalg.eigvalsh(J.T @ (M[:, None] * J)),
    }


def modal_overlap(params, system, q_eq, n_modes=8, rho=1.0, n_z=32, seed=2027):
    """How much of the decoder's tangent space lies in the low-frequency physical modes.

    The physical modes are the lowest generalised eigenvectors of (M, H) at the equilibrium
    ``q_eq``; the tangent space of the decoder at ``z`` is the column space of ``J(z)``.
    Both are orthonormalised in the mass metric and compared through the singular values of
    ``Q^T M Phi``, which are the cosines of the principal angles.

    Returns the mean squared cosine (the fraction of the tangent space captured by the
    physical modes) and the individual cosines.
    """
    from ..simulation.modal import modal_basis

    phi, mu = modal_basis(system, q_eq, n_modes)
    phi = jnp.asarray(phi)
    M = system.mass_free
    d = params["layers"][0][0].shape[1]
    z = sample_latents(n_z, d, seed=seed)

    # Only the numerically active latent directions span a tangent space; orthonormalising a
    # direction whose metric eigenvalue is ~0 would blow up and make the cosines meaningless.
    def one(zz):
        J = jax.jacfwd(lambda w: decode(params, w, rho))(zz)
        G = J.T @ (M[:, None] * J)
        evals, evecs = jnp.linalg.eigh(G)
        tol = 1e-6 * jnp.max(evals)
        # Zero out the numerically dead directions instead of dividing by their eigenvalue:
        # the shape stays static (needed for vmap) and they contribute nothing to the SVD.
        inv = jnp.where(evals > tol, 1.0 / jnp.sqrt(jnp.maximum(evals, tol)), 0.0)
        Q = J @ evecs @ jnp.diag(inv)
        return jnp.linalg.svd(Q.T @ (M[:, None] * phi), compute_uv=False), jnp.sum(evals > tol)

    cos, active = jax.vmap(one)(z)
    cos = np.asarray(cos)
    capture = np.sum(cos**2, axis=1) / np.maximum(np.asarray(active), 1)
    return {
        "modal_cos": cos,
        "modal_capture": float(np.mean(capture)),
        "modal_capture_min": float(np.min(capture)),
        "modal_active_dirs": float(np.mean(np.asarray(active))),
        "modal_eigs": np.asarray(mu).tolist(),
    }


def trajectory_error(qs_a, qs_b, system):
    """Mass-weighted RMS difference between two trajectories, plus a plain position RMSE."""
    a, b = jnp.stack(qs_a), jnp.stack(qs_b)
    dq = a - b
    m_err = jnp.sqrt(jnp.mean(jnp.sum(system.mass_free * dq**2, axis=1)))
    pos_err = jnp.sqrt(jnp.mean(jnp.sum(dq.reshape(dq.shape[0], -1, system.dim) ** 2, axis=-1)))
    return {"traj_mass_rms": float(m_err), "traj_pos_rms": float(pos_err)}
