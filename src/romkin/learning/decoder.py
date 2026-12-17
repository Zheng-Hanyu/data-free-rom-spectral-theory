"""Decoder network mapping latent coordinates to free degrees of freedom.

    q = f_theta(z) = base + rho * MLP(z)

``base`` is initialised to the seed configuration and is trained like any other
parameter; ``rho`` ramps from 0 to 1 during training so the network starts as the
constant seed map and grows outwards (seeded subspace exploration).
"""

import jax

from ..config import DTYPE
import jax.numpy as jnp


def init_decoder(key, latent_dim, n_out, base, width=128, n_layers=5):
    """``n_layers`` linear layers, ELU on all but the last.

    Weights and biases are drawn from U(-1/sqrt(in), 1/sqrt(in)), matching the default
    initialisation of equinox's ``Linear`` used by the reference implementation.
    """
    keys = jax.random.split(key, n_layers)
    layers = []
    in_dim = latent_dim
    for i in range(n_layers):
        out_dim = width if i < n_layers - 1 else n_out
        lim = 1.0 / jnp.sqrt(in_dim)
        k_w, k_b = jax.random.split(keys[i])
        W = jax.random.uniform(k_w, (out_dim, in_dim), minval=-lim, maxval=lim)
        b = jax.random.uniform(k_b, (out_dim,), minval=-lim, maxval=lim)
        layers.append((W, b))
        in_dim = out_dim
    return {"layers": layers, "base": jnp.asarray(base, dtype=DTYPE)}


def decode(params, z, rho=1.0):
    h = z
    layers = params["layers"]
    for i, (W, b) in enumerate(layers):
        h = W @ h + b
        if i < len(layers) - 1:
            h = jax.nn.elu(h)
    return params["base"] + rho * h


def decode_batch(params, z_batch, rho=1.0):
    return jax.vmap(lambda z: decode(params, z, rho))(z_batch)
