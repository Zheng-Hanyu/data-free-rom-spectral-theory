"""Train a single subspace model."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from romkin.physics import bistable_bar, cantilever_beam, cloth_ball  # noqa: E402
from romkin.physics.analytic import QuadraticSystem  # noqa: E402
from romkin.learning import train  # noqa: E402
from romkin.simulation import settle  # noqa: E402

SYSTEMS = {
    "bistable": bistable_bar,
    "cantilever": cantilever_beam,
    "cloth_ball": cloth_ball,
    "quadratic": lambda: QuadraticSystem([1.0, 2.0, 3.0, 10.0, 20.0, 100.0]),
}

# Per-system defaults. The paper's Table 1 values are used where our system matches theirs;
# the cantilever sigma is recalibrated because our beam has different mass and stiffness
# (sigma=0.5 gives stretch 0.45, inverted elements and 60x the energy, see docs/).
DEFAULTS = {
    "bistable": dict(sigma=1.0e-3, lam=0.5, latent_dim=8, width=128),
    "cantilever": dict(sigma=1.0e-2, lam=0.5, latent_dim=2, width=128),
    "cloth_ball": dict(sigma=0.05, lam=1.0, latent_dim=3, width=128),
    "quadratic": dict(sigma=1.0e-3, lam=1.0e3, latent_dim=2, width=64),
}


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--system", default="bistable", choices=list(SYSTEMS))
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--latent-dim", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--iters", type=int, default=1_000_000)
    p.add_argument("--block", type=int, default=1000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--sigma", type=float, default=None)
    p.add_argument("--sigma-mult", type=float, default=1.0,
                   help="multiply the system default sigma (used by sweeps)")
    p.add_argument("--sigma-dnorm", type=float, default=0.0,
                   help="dimension-normalised isometry: sigma = sigma0 * (D0/d)^alpha")
    p.add_argument("--sigma-dnorm-alpha", type=float, default=1.0)
    p.add_argument("--lam-dnorm", type=float, default=0.0,
                   help="lambda control: lam = lam0 * d / D0 (same chi as DNI)")
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--n-local", type=int, default=0)
    p.add_argument("--schedule", default="linear", choices=["linear", "fixed", "adaptive"])
    p.add_argument("--refine-frac", type=float, default=0.8)
    p.add_argument("--sampling", default="uniform", choices=["uniform", "paas"])
    p.add_argument("--paas-eta", type=float, default=0.25)
    p.add_argument("--paas-tau", type=float, default=1.0)
    p.add_argument("--paas-pool", type=int, default=512)
    p.add_argument("--paas-h", type=float, default=0.01)
    p.add_argument("--paas-dirs", type=int, default=2)
    p.add_argument("--paas-w-distort", type=float, default=1.0 / 3.0)
    p.add_argument("--paas-w-energy", type=float, default=1.0 / 3.0)
    p.add_argument("--paas-w-degenerate", type=float, default=1.0 / 3.0)
    p.add_argument("--paas-update-every", type=int, default=500)
    p.add_argument("--paas-warmup", type=float, default=0.05)
    p.add_argument("--paas-polish", type=float, default=0.15)
    p.add_argument("--paas-inv-tol", type=float, default=0.01)
    p.add_argument("--paas-shuffle", action="store_true")
    p.add_argument("--paas-r2-max", type=float, default=None,
                   help="chi-square cutoff on |z|^2 for the candidate pool")
    p.add_argument("--cloth-n", type=int, default=25)
    p.add_argument("--settle", type=int, default=0,
                   help="run the full-order simulator this many steps to get a low-energy seed")
    p.add_argument("--settle-h", type=float, default=0.05)
    p.add_argument("--val-size", type=int, default=64)
    p.add_argument("--eval-seed", type=int, default=2027)
    return p


def config_from_args(args):
    d = dict(DEFAULTS[args.system])
    for k in ("sigma", "lam", "latent_dim", "width"):
        v = getattr(args, k)
        if v is not None:
            d[k] = v
    d["sigma"] = d["sigma"] * args.sigma_mult
    if args.sigma_dnorm > 0:
        d["sigma"] = d["sigma"] * (args.sigma_dnorm / d["latent_dim"]) ** args.sigma_dnorm_alpha
    if args.lam_dnorm > 0:
        d["lam"] = d["lam"] * d["latent_dim"] / args.lam_dnorm
    cfg = dict(
        system=args.system, seed=args.seed, latent_dim=d["latent_dim"], width=d["width"],
        n_layers=args.layers, lr=args.lr, decay_every=250_000, decay_frac=0.5,
        batch_size=args.batch, n_iters=args.iters, block_size=args.block,
        sigma=d["sigma"], lam=d["lam"], beta=args.beta, n_local=args.n_local,
        schedule=args.schedule, eval_seed=args.eval_seed, val_size=args.val_size,
        sampling=args.sampling,
    )
    if args.schedule in ("fixed", "adaptive"):
        cfg["schedule_kwargs"] = {"refine_frac": args.refine_frac}
    if args.sampling == "paas":
        cfg["paas"] = dict(
            pool_size=args.paas_pool, eta=args.paas_eta, tau=args.paas_tau, h=args.paas_h,
            n_dirs=args.paas_dirs, w_distort=args.paas_w_distort, w_energy=args.paas_w_energy,
            w_degenerate=args.paas_w_degenerate, update_every=args.paas_update_every,
            warmup_frac=args.paas_warmup, polish_frac=args.paas_polish,
            inv_tol=args.paas_inv_tol, shuffle_scores=args.paas_shuffle,
            r2_max=args.paas_r2_max,
        )
    return cfg


def build_system(args):
    if args.system == "cloth_ball":
        return cloth_ball(n=args.cloth_n)
    return SYSTEMS[args.system]()


def main():
    args = build_parser().parse_args()
    cfg = config_from_args(args)
    cfg["settle"] = args.settle
    if args.system == "cloth_ball":
        cfg["cloth_n"] = args.cloth_n
    cfg["sigma_dnorm"] = args.sigma_dnorm
    cfg["sigma_dnorm_alpha"] = args.sigma_dnorm_alpha
    cfg["lam_dnorm"] = args.lam_dnorm
    system = build_system(args)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2)
    print(f"system={args.system} n_free={system.n_free} cfg={json.dumps(cfg)}", flush=True)
    base = None
    if args.settle > 0:
        q0 = system.init_state[system.free_idx]
        base = settle(system, q0, args.settle, h=args.settle_h)
        print(f"settled seed: E={float(system.potential_energy(base)):.6e}", flush=True)
    train(system, cfg, args.out, base=base)


if __name__ == "__main__":
    main()
