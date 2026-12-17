"""Run the evaluation on every trained model in a directory, in parallel over the GPUs."""

import argparse
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PYTHON = os.environ.get("ROMKIN_PYTHON", sys.executable)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    p.add_argument("--pattern", default="*/model.npz")
    p.add_argument("--gpus", default="1,2,3,4,5")
    p.add_argument("--n-ref", type=int, default=24)
    p.add_argument("--n-steps", type=int, default=60)
    p.add_argument("--n-modes", type=int, default=8)
    p.add_argument("--maxiter", type=int, default=150)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    gpus = [g for g in args.gpus.split(",") if g]
    models = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.runs, args.pattern)))
    models = [m for m in models if args.force or not os.path.exists(os.path.join(m, "eval.json"))]
    print(f"{len(models)} models to evaluate", flush=True)

    pending, running, free = list(models), [], list(gpus)
    while pending or running:
        while pending and free:
            run = pending.pop(0)
            gpu = free.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, XLA_PYTHON_CLIENT_PREALLOCATE="false")
            cmd = [PYTHON, os.path.join(HERE, "evaluate.py"), "--model", run,
                   "--n-ref", str(args.n_ref), "--n-steps", str(args.n_steps),
                   "--n-modes", str(args.n_modes), "--maxiter", str(args.maxiter)]
            log = open(os.path.join(run, "eval.log"), "w")
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            running.append((proc, run, gpu, log, time.time()))
        time.sleep(5.0)
        for item in list(running):
            proc, run, gpu, log, t0 = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                free.append(gpu)
                ok = proc.returncode == 0 and os.path.exists(os.path.join(run, "eval.json"))
                print(f"[{'ok' if ok else 'FAIL'}] {os.path.basename(run)} "
                      f"({time.time() - t0:.0f}s, {len(pending)} left)", flush=True)


if __name__ == "__main__":
    main()
