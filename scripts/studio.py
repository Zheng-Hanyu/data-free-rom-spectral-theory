"""Launch the interactive studio."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from romkin.physics import bistable_bar, cantilever_beam, cloth_ball  # noqa: E402
from romkin.ui.studio import Studio  # noqa: E402

SYSTEMS = {"bistable": bistable_bar, "cantilever": cantilever_beam, "cloth_ball": cloth_ball}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--system", default="bistable", choices=list(SYSTEMS))
    p.add_argument("--models", nargs="+", required=True,
                   help="run directories, each containing model.npz and config.json")
    p.add_argument("--h", type=float, default=0.05)
    p.add_argument("--maxiter", type=int, default=150)
    p.add_argument("--modal", action="store_true",
                   help="also build the linear modal baseline (needs a dense Hessian)")
    p.add_argument("--cloth-n", type=int, default=25)
    p.add_argument("--selftest", type=int, default=0,
                   help="build the scene and drive N frames without opening a window")
    p.add_argument("--shot", default=None,
                   help="run the real UI, save a screenshot including the UI to this path")
    p.add_argument("--warmup", type=int, default=200,
                   help="simulation steps to run before the --shot screenshot")
    args = p.parse_args()

    system = cloth_ball(n=args.cloth_n) if args.system == "cloth_ball" else SYSTEMS[args.system]()
    studio = Studio(system, args.models, h=args.h, maxiter=args.maxiter, use_modal=args.modal)
    studio.run(frames=args.selftest if args.selftest > 0 else None,
               shot=args.shot, warmup=args.warmup)


if __name__ == "__main__":
    main()
