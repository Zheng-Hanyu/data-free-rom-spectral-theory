"""Data-free subspace training loop.

The training step never forward-integrates the dynamics and never touches simulation data:
it samples latent coordinates, decodes them, and differentiates the potential energy of the
decoded configuration.

Two orthogonal controllers can be switched on independently:
  * the exploration schedule (linear / fixed+refine / adaptive) controls how fast the
    decoder is allowed to leave the seed configuration;
  * the sampler (uniform / PAAS) controls *where* in latent space training effort goes.
"""

import csv
import json
import os
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..config import DTYPE
from .decoder import init_decoder
from .losses import batch_loss, local_metric_spectrum
from .paas import default_paas_config, draw_batch, eta_schedule, make_pool_updater
from .schedule import make_schedule


def make_optimizer(lr=1e-4, decay_every=250000, decay_frac=0.5):
    """Adam with the paper's schedule: lr halves every ``decay_every`` steps."""
    return optax.adam(
        optax.exponential_decay(lr, transition_steps=decay_every, decay_rate=decay_frac, staircase=True)
    )


# -- checkpointing ------------------------------------------------------------
def flatten_params(params):
    out = {"base": np.asarray(params["base"])}
    for i, (W, b) in enumerate(params["layers"]):
        out[f"W{i}"] = np.asarray(W)
        out[f"b{i}"] = np.asarray(b)
    return out


def unflatten_params(d, n_layers):
    return {
        "layers": [(jnp.asarray(d[f"W{i}"]), jnp.asarray(d[f"b{i}"])) for i in range(n_layers)],
        "base": jnp.asarray(d["base"]),
    }


def save_params(path, params, n_layers, meta=None):
    np.savez(path, **flatten_params(params))
    if meta is not None:
        with open(os.path.splitext(path)[0] + ".json", "w") as fh:
            json.dump(meta, fh, indent=2)


def load_params(path, n_layers):
    with np.load(path) as d:
        return unflatten_params({k: d[k] for k in d.files}, n_layers)


# -- training -----------------------------------------------------------------
def train(system, cfg, out_dir, log_every=20, verbose=True, base=None):
    """Train a decoder for ``system``. ``cfg`` is a dict, see scripts/train.py.

    ``base`` overrides the seed configuration the decoder starts from.
    """
    os.makedirs(out_dir, exist_ok=True)
    B, d = cfg["batch_size"], cfg["latent_dim"]
    n_local = int(cfg.get("n_local", 0))
    ef = system.zero_force

    key = jax.random.PRNGKey(cfg["seed"])
    key, k_init = jax.random.split(key)
    seed = system.init_state[system.free_idx] if base is None else base
    params = init_decoder(k_init, d, system.n_free, seed, cfg["width"], cfg["n_layers"])
    opt = make_optimizer(cfg["lr"], cfg["decay_every"], cfg["decay_frac"])
    opt_state = opt.init(params)

    n_blocks = max(1, cfg["n_iters"] // cfg["block_size"])

    # -- sampler ---------------------------------------------------------------
    sampling = cfg.get("sampling", "uniform")
    paas_cfg = None
    if sampling == "paas":
        paas_cfg = default_paas_config(d, **cfg.get("paas", {}))
        updater = make_pool_updater(system, ef, paas_cfg)
        state = {"pool": jnp.zeros((paas_cfg["pool_size"], d)),
                 "hard_probs": jnp.full((paas_cfg["pool_size"],), 1.0 / paas_cfg["pool_size"])}
        update_every_blocks = max(1, paas_cfg["update_every"] // cfg["block_size"])
    else:
        updater = None
        state = {"pool": jnp.zeros((1, d)), "hard_probs": jnp.ones(1)}
        update_every_blocks = None

    def loss_fn(p, z, rho, sigma, lam, beta):
        return batch_loss(p, z, rho, sigma, lam, system, ef, beta, n_local)

    @partial(jax.jit, static_argnums=(7, 9))
    def block(params, opt_state, key, rho, sigma, lam, beta, n_steps, state, n_hard):
        def body(carry, _):
            params, opt_state, key = carry
            key, sub = jax.random.split(key)
            z = draw_batch(sub, B, d, state, n_hard)
            (loss, stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                params, z, rho, sigma, lam, beta)
            updates, opt_state = opt.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state, key), (loss, stats)

        (params, opt_state, key), (losses, stats) = jax.lax.scan(
            body, (params, opt_state, key), None, length=n_steps
        )
        return params, opt_state, key, jnp.mean(losses), jax.tree_util.tree_map(jnp.mean, stats)

    @jax.jit
    def validate(params, z_val, rho, sigma, lam, beta):
        return batch_loss(params, z_val, rho, sigma, lam, system, ef, beta, n_local)[1]

    @jax.jit
    def rank_stats(params, z_rank, rho):
        """Effective rank of the pull-back metric, the mode-collapse diagnostic.

        Eigenvalues are clamped before the entropy: round-off can make the smallest ones
        slightly negative, which would otherwise turn the whole statistic into NaN.
        """
        spec = jax.vmap(lambda zz: local_metric_spectrum(params, zz, rho, system))(z_rank)
        e = jnp.maximum(spec, 0.0)
        p = e / jnp.maximum(jnp.sum(e, axis=1, keepdims=True), 1e-30)
        reff = jnp.exp(-jnp.sum(jnp.where(p > 0.0, p * jnp.log(jnp.maximum(p, 1e-300)), 0.0), axis=1))
        return jnp.mean(reff), jnp.mean(jnp.sum(spec, axis=1))

    schedule = make_schedule(cfg["schedule"], **cfg.get("schedule_kwargs", {}))
    z_val = jax.random.normal(jax.random.PRNGKey(cfg["eval_seed"]), (cfg["val_size"], d))
    z_rank = jax.random.normal(jax.random.PRNGKey(cfg["eval_seed"] + 1),
                               (cfg.get("rank_size", 16), d))

    rows, metrics = [], None
    pool_stats = {"eta": 0.0, "n_hard": 0.0, "score_distort": float("nan"),
                  "score_energy": float("nan"), "score_degenerate": float("nan"),
                  "pool_reff": float("nan"), "pool_trG": float("nan"),
                  "pool_scale_defect": float("nan"), "pool_norm": float("nan"),
                  "hard_norm": float("nan"), "frac_ok": float("nan")}
    csv_path = os.path.join(out_dir, "train.csv")
    log_every = max(1, min(log_every, n_blocks // 20 or 1))
    t0 = time.time()
    with open(csv_path, "w", newline="") as fh:
        writer = None
        for b in range(n_blocks):
            step = b * cfg["block_size"]
            rho = schedule.rho(step, cfg["n_iters"], metrics)
            args = (DTYPE(rho), DTYPE(cfg["sigma"]), DTYPE(cfg["lam"]), DTYPE(cfg["beta"]))

            if updater is not None:
                progress = (step + cfg["block_size"]) / cfg["n_iters"]
                eta = eta_schedule(progress, paas_cfg["eta"], paas_cfg["warmup_frac"],
                                   paas_cfg["polish_frac"])
                n_hard = int(round(eta * B))
                pool_stats["eta"] = float(eta)
                pool_stats["n_hard"] = float(n_hard)
                if n_hard > 0 and b % update_every_blocks == 0:
                    key, k_upd = jax.random.split(key)
                    state, fresh = updater(params, args[0], args[1], k_upd)
                    pool_stats.update({k: float(v) for k, v in fresh.items()})
            else:
                n_hard = 0

            params, opt_state, key, loss, _ = block(params, opt_state, key, *args,
                                                    cfg["block_size"], state, n_hard)
            vstats = validate(params, z_val, *args)
            metrics = {k: float(v) for k, v in vstats.items()}
            reff, trace = rank_stats(params, z_rank, args[0])
            metrics["eff_rank"] = float(reff)
            metrics["metric_trace"] = float(trace)
            row = {"step": step + cfg["block_size"], "rho": float(rho), "loss": float(loss),
                   "time": time.time() - t0, **metrics, **pool_stats}
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if verbose and b % log_every == 0:
                print(f"[{row['step']:>8d}] rho={rho:.3f} loss={row['loss']:.4e} "
                      f"E={metrics['energy']:.4e} stretch={metrics['stretch_median']:.3f} "
                      f"inv={metrics['inversion']:.3f} r_eff={metrics['eff_rank']:.2f} "
                      f"t={row['time']:.0f}s", flush=True)

    meta = dict(cfg)
    meta["train_seconds"] = time.time() - t0
    meta["final"] = metrics
    meta["forced_advances"] = getattr(schedule, "forced_advances", 0)
    save_params(os.path.join(out_dir, "model.npz"), params, cfg["n_layers"], meta)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return params, rows, meta
