"""Experiment scheduler.

Runs a list of training jobs across a pool of GPUs, one process per GPU, with no
distributed training: each model needs well under 1 GB, so the GPUs are used for
experiment-level parallelism instead.
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRAIN = os.path.join(HERE, "train.py")
PYTHON = os.environ.get("ROMKIN_PYTHON", sys.executable)


BASE_KEYS = {"system", "method", "latent_dim", "seed", "tag"}


def job_name(cfg):
    parts = [cfg["system"], cfg["method"], f"d{cfg['latent_dim']}", f"s{cfg['seed']}"]
    for key in sorted(cfg):
        if key not in BASE_KEYS:
            parts.append(f"{key}{cfg[key]}")
    if cfg.get("tag"):
        parts.append(cfg["tag"])
    return "_".join(parts)


def build_jobs(space):
    keys = list(space)
    for combo in itertools.product(*(space[k] for k in keys)):
        cfg = dict(zip(keys, combo))
        cfg.setdefault("method", "original")
        yield cfg


def to_cli(cfg, out_dir):
    cmd = [PYTHON, TRAIN, "--out", out_dir, "--system", cfg["system"],
           "--seed", str(cfg["seed"]), "--latent-dim", str(cfg["latent_dim"])]
    for key, flag in (("iters", "--iters"), ("sigma", "--sigma"), ("sigma_mult", "--sigma-mult"), ("sigma_dnorm", "--sigma-dnorm"), ("sigma_dnorm_alpha", "--sigma-dnorm-alpha"), ("lam_dnorm", "--lam-dnorm"), ("lam", "--lam"),
                      ("width", "--width"), ("block", "--block"), ("batch", "--batch")):
        if key in cfg:
            cmd += [flag, str(cfg[key])]
    method = cfg.get("method", "original")
    schedule = {"original": "linear", "fixed": "fixed", "fae": "adaptive",
                "paas": "fixed", "combined": "adaptive",
                "paas_shuffle": "fixed"}.get(method, "linear")
    cmd += ["--schedule", schedule]
    if method in ("paas", "combined", "paas_shuffle"):
        cmd += ["--sampling", "paas"]
    elif cfg.get("sampling"):
        cmd += ["--sampling", cfg["sampling"]]
    if method == "paas_shuffle" or cfg.get("paas_shuffle"):
        cmd += ["--paas-shuffle"]
    for key, flag in (("paas_eta", "--paas-eta"), ("paas_tau", "--paas-tau"),
                      ("paas_pool", "--paas-pool"), ("paas_h", "--paas-h"),
                      ("paas_dirs", "--paas-dirs"),
                      ("paas_w_distort", "--paas-w-distort"),
                      ("paas_w_energy", "--paas-w-energy"),
                      ("paas_w_degenerate", "--paas-w-degenerate"),
                      ("paas_update_every", "--paas-update-every"),
                      ("paas_warmup", "--paas-warmup"), ("paas_polish", "--paas-polish"),
                      ("paas_inv_tol", "--paas-inv-tol"),
                      ("refine_frac", "--refine-frac"), ("cloth_n", "--cloth-n"),
                      ("settle", "--settle")):
        if key in cfg:
            cmd += [flag, str(cfg[key])]
    return cmd


def run(jobs, gpus, runs_dir, dry_run=False, max_parallel=None):
    os.makedirs(runs_dir, exist_ok=True)
    pending = list(jobs)
    running = []
    free = list(gpus)
    max_parallel = max_parallel or len(gpus)
    done, failed = [], []

    while pending or running:
        while pending and free and len(running) < max_parallel:
            cfg = pending.pop(0)
            name = job_name(cfg)
            out_dir = os.path.join(runs_dir, name)
            if os.path.exists(os.path.join(out_dir, "model.npz")):
                print(f"[skip] {name} (already trained)", flush=True)
                done.append(name)
                continue
            os.makedirs(out_dir, exist_ok=True)
            gpu = free.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                       XLA_PYTHON_CLIENT_PREALLOCATE="false")
            log = open(os.path.join(out_dir, "stdout.log"), "w")
            if dry_run:
                print("[dry] " + " ".join(to_cli(cfg, out_dir)), flush=True)
                free.insert(0, gpu)
                done.append(name)
                continue
            proc = subprocess.Popen(to_cli(cfg, out_dir), env=env, stdout=log,
                                    stderr=subprocess.STDOUT, cwd=ROOT)
            print(f"[start] {name} on GPU {gpu} (pid {proc.pid})", flush=True)
            running.append((proc, name, gpu, log, time.time()))

        time.sleep(5.0)
        for item in list(running):
            proc, name, gpu, log, t0 = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                free.append(gpu)
                ok = proc.returncode == 0 and os.path.exists(
                    os.path.join(runs_dir, name, "model.npz"))
                (done if ok else failed).append(name)
                print(f"[{'done' if ok else 'FAIL'}] {name} "
                      f"({time.time() - t0:.0f}s, {len(pending)} queued)", flush=True)

    print(f"\nfinished: {len(done)} ok, {len(failed)} failed")
    if failed:
        print("failed:", ", ".join(failed))
    return done, failed


SPACES = {
    "pilot": dict(system=["bistable", "cantilever"],
                  method=["original", "fixed", "fae", "paas", "paas_shuffle", "combined"],
                  latent_dim=[8, 16], seed=[0, 1], iters=[100_000]),
    "formal": dict(system=["bistable", "cantilever"],
                   method=["original", "fixed", "fae", "paas", "paas_shuffle", "combined"],
                   latent_dim=[4, 8, 16], seed=[11, 22, 33, 44, 55], iters=[1_000_000]),
    "highdim": dict(system=["cantilever"], method=["fixed", "paas", "paas_shuffle"],
                    latent_dim=[2, 4, 8, 16, 32], seed=[11, 22, 33], iters=[1_000_000]),
    # does the effective rank saturate as the nominal dimension grows?
    "rank_d": dict(system=["bistable", "cantilever"], method=["fixed"],
                   latent_dim=[2, 4, 8, 16, 32], seed=[11, 22, 33], iters=[1_000_000]),
    "paas_ablation": dict(system=["cantilever"], method=["paas"],
                          latent_dim=[8], seed=[11, 22, 33], iters=[300_000],
                          paas_eta=[0.0, 0.125, 0.25, 0.5]),
    # paper Fig.1 scene: the reference implementation has no cloth, so this is ours
    "cloth": dict(system=["cloth_ball"], method=["fixed", "paas"],
                  latent_dim=[3, 8], seed=[11, 22], iters=[1_000_000],
                  cloth_n=[33], settle=[200]),
    # rank/energy trade-off: the same subspace dimension at different isometry weights
    "lambda": dict(system=["bistable", "cantilever"], method=["fixed"],
                   latent_dim=[8], seed=[11, 22, 33], iters=[1_000_000],
                   lam=[0.125, 0.5, 2.0, 8.0, 32.0]),
    # the target isometry scale, which sets how large the learned manifold is
    "sigma": dict(system=["bistable", "cantilever"], method=["fixed"],
                  latent_dim=[8], seed=[11, 22, 33], iters=[1_000_000],
                  sigma_mult=[0.1, 1.0, 10.0, 100.0]),
    # is the effective rank a converged property, or an artefact of stopping early?
    "length": dict(system=["bistable"], method=["fixed"], latent_dim=[8],
                   seed=[11, 22, 33], iters=[200_000, 500_000, 1_000_000, 2_000_000]),
    # network capacity and initialisation
    "capacity": dict(system=["bistable"], method=["fixed"], latent_dim=[8],
                     seed=[11, 22, 33], iters=[1_000_000], width=[64, 128, 256]),
    # fully overridden by --override; kept here so ad-hoc probes can reuse the scheduler
    "probe": dict(system=["bistable"], method=["fixed"], latent_dim=[8], seed=[0],
                  iters=[200_000]),
    "method200k": dict(system=["bistable"], method=["fixed"], latent_dim=[8],
                       seed=[0], iters=[200_000]),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--space", default="pilot", choices=list(SPACES))
    p.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"))
    p.add_argument("--gpus", default="1,2,3,4,5")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-parallel", type=int, default=None)
    p.add_argument("--override", default=None, help="JSON dict merged into every job")
    p.add_argument("--jobs-file", default=None,
                   help="JSON file with an explicit list of job dicts (overrides --space)")
    args = p.parse_args()

    gpus = [int(g) for g in args.gpus.split(",") if g != ""]
    if args.jobs_file:
        with open(args.jobs_file) as fh:
            jobs = json.load(fh)
        space_name = os.path.splitext(os.path.basename(args.jobs_file))[0]
    else:
        space = dict(SPACES[args.space])
        if args.override:
            space.update(json.loads(args.override))
        jobs = list(build_jobs(space))
        space_name = args.space
    print(f"{len(jobs)} jobs, GPUs {gpus}", flush=True)
    run(jobs, gpus, os.path.join(args.runs_dir, space_name), dry_run=args.dry_run,
        max_parallel=args.max_parallel)


if __name__ == "__main__":
    main()
