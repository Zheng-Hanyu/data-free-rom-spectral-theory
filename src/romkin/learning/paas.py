"""Physics-aware adaptive sampling (PAAS).

The paper samples latent coordinates from a fixed distribution p0 = N(0, I) throughout
training. PAAS replaces that with a mixture

    p_train(z) = (1 - eta) p0(z) + eta p_hard(z),      p_hard(z_i) ~ exp(S(z_i) / tau)

where S combines three physical indicators evaluated on a candidate pool:

    D(z)  local distance distortion - does the decoder realise the target isometry scale
          locally?  D(z) = E_u[ log^2( |f(z+hu) - f(z)|_M / (s(rho) h) ) ]
    P(z)  potential energy of the decoded configuration
    C(z)  local degeneracy 1 - r_eff(G(z)) / d,  G = J^T M J

Each indicator is mapped to [0, 1] by quantile clipping before being combined, the combined
score is standardised, and candidates in the far tail or with inverted elements are dropped
entirely: the tail is where the decoder extrapolates and the isometry error is irreducible,
so spending capacity there is wasted.

Only the "biased" variant is implemented. With an atomic p_hard supported on the candidate
pool, the importance weight p0 / p_train is exactly zero for pool samples, so an
importance-corrected variant has the same expectation as the baseline with a larger
variance; see docs/paas_math.md section 2.
"""

import jax
import jax.numpy as jnp

from .decoder import decode


def quantile_normalize(x, qlo=0.01, qhi=0.99):
    """Clip to the [qlo, qhi] quantile range and map to [0, 1]."""
    lo = jnp.quantile(x, qlo)
    hi = jnp.quantile(x, qhi)
    return (jnp.clip(x, lo, hi) - lo) / (hi - lo + 1e-12)


def _masked_mean(x, mask):
    return jnp.sum(x * mask) / jnp.maximum(jnp.sum(mask), 1.0)


def _masked_std(x, mask, mean):
    var = jnp.sum(mask * (x - mean) ** 2) / jnp.maximum(jnp.sum(mask), 1.0)
    return jnp.sqrt(var)


def compute_pool_state(params, system, rho, sigma, ext_force, key, cfg):
    """Sample a candidate pool, score it, and return the hard-sample distribution."""
    k_pool, k_dir = jax.random.split(key)
    N, d = cfg["pool_size"], cfg["latent_dim"]
    h = cfg["h"]
    s = jnp.sqrt(2.0 * rho * sigma)

    Z = jax.random.normal(k_pool, (N, d))
    Q = jax.vmap(lambda z: decode(params, z, rho))(Z)
    E = jax.vmap(lambda q: system.potential_energy(q, ext_force))(Q)
    inv = jax.vmap(system.inversion_rate)(Q)
    ok = (jnp.sum(Z**2, axis=-1) <= cfg["r2_max"]) & (inv <= cfg["inv_tol"])

    parts = {}
    score = jnp.zeros(N)

    if cfg["w_distort"] > 0:
        K = cfg["n_dirs"]
        U = jax.random.normal(k_dir, (K, d))
        U = U / jnp.linalg.norm(U, axis=1, keepdims=True)
        Zp = Z[:, None, :] + h * U[None, :, :]
        Qp = jax.vmap(lambda z: decode(params, z, rho))(Zp.reshape(N * K, d)).reshape(N, K, -1)
        dQ = Qp - Q[:, None, :]
        num = jnp.sqrt(jnp.sum(system.mass_free[None, None, :] * dQ**2, axis=-1))
        D_raw = jnp.mean(jnp.log(num / (s * h) + 1e-8) ** 2, axis=1)
        score = score + cfg["w_distort"] * quantile_normalize(D_raw)
        parts["score_distort"] = _masked_mean(D_raw, ok)

    if cfg["w_energy"] > 0:
        score = score + cfg["w_energy"] * quantile_normalize(E)
        parts["score_energy"] = _masked_mean(E, ok)

    if cfg["w_degenerate"] > 0:
        J = jax.vmap(jax.jacfwd(lambda z: decode(params, z, rho)))(Z)
        G = jnp.einsum("nia,i,nib->nab", J, system.mass_free, J)
        mu = jnp.linalg.eigvalsh(G)
        trG = jnp.sum(mu, axis=-1)
        p = mu / (trG[:, None] + 1e-30)
        reff = jnp.exp(-jnp.sum(p * jnp.log(p + 1e-30), axis=-1))
        C_raw = 1.0 - reff / d
        score = score + cfg["w_degenerate"] * quantile_normalize(C_raw)
        parts["score_degenerate"] = _masked_mean(C_raw, ok)
        parts["pool_reff"] = _masked_mean(reff, ok)
        parts["pool_trG"] = _masked_mean(trG, ok)
        parts["pool_scale_defect"] = _masked_mean(jnp.log(trG / (d * s**2) + 1e-30), ok)

    if cfg.get("shuffle_scores", False):
        # Control: same mixture and same entropy, but the score carries no information.
        score = jax.random.permutation(k_pool, score)

    mean = _masked_mean(score, ok)
    std = _masked_std(score, ok, mean)
    S_std = jnp.where(ok, (score - mean) / (std + 1e-12), -jnp.inf)
    pi = jax.nn.softmax(S_std / cfg["tau"])
    pi = jnp.minimum(pi, cfg["pi_max"])
    pi = pi / jnp.sum(pi)
    pi = jnp.where(jnp.sum(ok) > 0, pi, jnp.full((N,), 1.0 / N))

    # Diagnostic: if the hard distribution drifts towards the tail, the effort is being spent
    # where the decoder extrapolates and the isometry error is irreducible.
    znorm = jnp.linalg.norm(Z, axis=-1)
    parts["pool_norm"] = jnp.mean(znorm)
    parts["hard_norm"] = jnp.sum(pi * znorm)
    parts["frac_ok"] = jnp.mean(ok.astype(Z.dtype))
    return {"pool": Z, "hard_probs": pi}, parts


def draw_batch(key, batch_size, latent_dim, state, n_hard):
    """Stratified batch: ``batch_size - n_hard`` fresh p0 samples plus ``n_hard`` pool samples."""
    n_base = batch_size - n_hard
    k_base, k_hard = jax.random.split(key)
    z_base = jax.random.normal(k_base, (n_base, latent_dim))
    if n_hard == 0:
        return z_base
    idx = jax.random.choice(k_hard, state["pool"].shape[0], shape=(n_hard,),
                            p=state["hard_probs"])
    return jnp.concatenate([z_base, state["pool"][idx]], axis=0)


def eta_schedule(progress, eta_max, warmup_frac=0.05, polish_frac=0.15):
    """Ramp eta up during warm-up and back to zero for the final polish phase."""
    if progress <= 0.0 or progress >= 1.0:
        return 0.0
    return eta_max * min(1.0, progress / warmup_frac) * min(1.0, (1.0 - progress) / polish_frac)


def default_paas_config(latent_dim, **overrides):
    cfg = dict(latent_dim=latent_dim, pool_size=512, eta=0.25, tau=1.0, h=1.0e-2, n_dirs=2,
               w_distort=1.0 / 3.0, w_energy=1.0 / 3.0, w_degenerate=1.0 / 3.0,
               update_every=500, warmup_frac=0.05, polish_frac=0.15, shuffle_scores=False,
               inv_tol=0.01, pi_max=None, r2_max=None)
    cfg.update(overrides)
    if cfg["pi_max"] is None:
        cfg["pi_max"] = 10.0 / cfg["pool_size"]
    if cfg["r2_max"] is None:
        cfg["r2_max"] = float(_chi2_999(latent_dim))
    return cfg


def _chi2_999(d):
    """0.999 quantile of chi-squared with d degrees of freedom (Wilson-Hilferty)."""
    from scipy.stats import chi2
    return float(chi2.ppf(0.999, d))


def make_pool_updater(system, ext_force, cfg):
    """Jitted pool refresh: (params, rho, sigma, key) -> (state, parts)."""
    @jax.jit
    def update(params, rho, sigma, key):
        return compute_pool_state(params, system, rho, sigma, ext_force, key, cfg)

    return update
