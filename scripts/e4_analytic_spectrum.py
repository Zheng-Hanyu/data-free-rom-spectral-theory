"""E4: does the learned metric spectrum follow the physical stiffness spectrum?

Three analytic quadratic systems with prescribed stiffness spectra are trained with the
data-free objective, and the spectrum of the pull-back metric G = J^T M J is compared with a
mean-field prediction. The prediction optimises, over the number of used modes m and their
common scale a, the same objective the network is trained on:

    L(m, a) = 0.5 a^2 sum_{i<=m} w_i^2
              + lam_eff * 0.25 * [ (log(s^2/a^2) + psi(d/2) - psi(m/2))^2
                                   + psi'(d/2) + psi'(m/2) ]

where w_i^2 are the eigenvalues of K, s^2 = 2 rho sigma, and lam_eff = (B-1) lam is the
effective weight of the pairwise term in the implementation.

Runs on CPU in minutes; no FEM and no GPU required.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from scipy.special import digamma, lambertw, polygamma

from romkin.physics.analytic import SPECTRA, spectrum_system  # noqa: E402
from romkin.learning.trainer import train  # noqa: E402
from romkin.evaluation.metrics import metric_spectrum, sample_latents  # noqa: E402
from romkin.learning.decoder import decode  # noqa: E402


def predict(k_eigs, d, sigma, lam, batch=32, rho=1.0):
    """Exact solution within the equal-scale active-mode family.

    Assumes a quadratic potential, a linear decoder, isotropic Gaussian latents and a
    positive definite mass matrix. The optimal scale has a Lambert W closed form, so no
    numerical optimisation is needed:

        w_m = W0(S_m s^2 e^{c_m} / l),   a_m^2 = l w_m / S_m,
        F_m = (l/4) (w_m^2 + 2 w_m + v_m)

    with S_m = sum_{i<=m} k_i, c_m = psi(d/2) - psi(m/2) and
    v_m = psi_1(m/2) - psi_1(d/2). Note the minus sign in v_m: the latent distance and the
    decoded distance come from the same random vector, so they are not independent. The
    earlier implementation used psi_1(d/2) + psi_1(m/2), which differs by the constant
    (l/2) psi_1(d/2) and therefore leaves the optimal m and a unchanged.

    Returns ((m, a2, loss), candidates).
    """
    k = np.sort(np.asarray(k_eigs, dtype=np.float64))[:d]
    s2 = 2.0 * rho * sigma
    ell = (batch - 1) * lam
    best, cands = None, []
    for m in range(1, d + 1):
        S = float(np.sum(k[:m]))
        c = float(digamma(d / 2.0) - digamma(m / 2.0))
        v = float(polygamma(1, m / 2.0) - polygamma(1, d / 2.0))
        b = s2 * np.exp(c)
        if S == 0.0:
            w, a2 = 0.0, b
        else:
            w = float(lambertw(S * b / ell).real)
            a2 = ell * w / S
        loss = 0.5 * S * a2 + ell / 4.0 * (w * w + v)
        cands.append((m, a2, loss))
        if best is None or loss < best[2]:
            best = (m, a2, loss)
    return best, cands


def run_one(kind, d, lam, sigma, n_layers, seed, iters, out_dir):
    system = spectrum_system(kind)
    cfg = dict(seed=seed, latent_dim=d, width=64, n_layers=n_layers, lr=1e-3,
               decay_every=100000, decay_frac=0.5, batch_size=32, n_iters=iters,
               block_size=500, sigma=sigma, lam=lam, beta=0.0, n_local=0,
               schedule="fixed", schedule_kwargs={"refine_frac": 0.5},
               eval_seed=2027, val_size=64, rank_size=32)
    params, _, meta = train(system, cfg, out_dir, verbose=False)

    z = sample_latents(64, d, seed=2027)
    spec = metric_spectrum(params, system, z)
    energy = float(np.mean(jax_energy(system, params, z)))
    return {
        "system": kind, "d": d, "lam": lam, "sigma": sigma, "n_layers": n_layers,
        "decoder": "linear" if n_layers == 1 else "mlp", "seed": seed,
        "k_eigs": np.sort(SPECTRA[kind]).tolist(),
        "metric_spectrum": np.sort(spec["mean_metric_spectrum"])[::-1].tolist(),
        "eff_rank_pointwise": spec["effective_rank"],
        "eff_rank_of_mean": spec["effective_rank_of_mean"],
        "metric_trace": spec["metric_trace"],
        "metric_min_eig": spec["metric_min_eig"],
        "metric_cond": spec["metric_cond"],
        "energy": energy,
        "stretch": meta["final"]["stretch_median"],
        "train_seconds": meta["train_seconds"],
    }


def jax_energy(system, params, z):
    import jax
    return jax.vmap(lambda zz: system.potential_energy(decode(params, zz, 1.0)))(z)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/e4")
    p.add_argument("--iters", type=int, default=60000)
    p.add_argument("--dims", default="4,8")
    p.add_argument("--lams", default="0.5,8.0")
    p.add_argument("--sigmas", default="0.001")
    p.add_argument("--layers", default="1,5")
    p.add_argument("--seeds", default="0")
    p.add_argument("--systems", default="uniform,three_soft,geometric")
    p.add_argument("--shard", default="0/1", help="i/n: run only shard i of n")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    si, sn = (int(x) for x in args.shard.split("/"))
    kinds = [k for k in args.systems.split(",") if k in SPECTRA]
    results = []
    jobs = [(k, d, lam, sg, nl, sd)
            for k in kinds
            for d in [int(x) for x in args.dims.split(",")]
            for lam in [float(x) for x in args.lams.split(",")]
            for sg in [float(x) for x in args.sigmas.split(",")]
            for nl in [int(x) for x in args.layers.split(",")]
            for sd in [int(x) for x in args.seeds.split(",")]]
    jobs = jobs[si::sn]
    for kind, d, lam, sigma, nl, seed in jobs:
        name = f"{kind}_d{d}_lam{lam}_sig{sigma}_L{nl}_s{seed}"
        row = run_one(kind, d, lam, sigma, nl, seed, args.iters, os.path.join(args.out, name))
        (pm, pa2, ploss), _ = predict(SPECTRA[kind], d, sigma, lam)
        row["pred_m"] = pm
        row["pred_a2"] = pa2
        row["pred_loss"] = ploss
        results.append(row)
        print(f"{name:44s} r_eff(pt)={row['eff_rank_pointwise']:.2f} "
              f"r_eff(mean)={row['eff_rank_of_mean']:.2f} pred_m={pm} "
              f"trG={row['metric_trace']:.4f} E={row['energy']:.3f} "
              f"stretch={row['stretch']:.3f}", flush=True)
    with open(os.path.join(args.out, f"results_{si}of{sn}.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nwrote {os.path.join(args.out, f'results_{si}of{sn}.json')}")


if __name__ == "__main__":
    main()
