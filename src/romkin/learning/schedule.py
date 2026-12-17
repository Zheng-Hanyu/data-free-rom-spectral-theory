"""Exploration schedules for rho, the scale of the decoder's deviation from the seed.

Three variants are compared in the experiments:

* ``linear``   - the paper's schedule, rho = step / total.
* ``fixed``    - ramp to 1 over the first ``refine_frac`` of training, then train at full
                 scale. This is the control that isolates "more full-scale training" from
                 "smarter exploration".
* ``adaptive`` - feedback controller: advance only while the realised isometry scale is
                 close to target and no elements are inverted, with a floor that forces
                 rho to reach 1 by ``refine_frac`` so every variant ends at the same scale.
"""

import numpy as np


class LinearSchedule:
    name = "linear"

    def __init__(self, refine_frac=1.0):
        self.refine_frac = refine_frac

    def rho(self, step, total, metrics=None):
        return min(1.0, step / (self.refine_frac * total))


class AdaptiveSchedule:
    name = "adaptive"

    def __init__(self, initial_rho=0.02, increment=0.02, scale_tol=0.25, inversion_tol=0.01,
                 refine_frac=0.8, warmup_frac=0.05):
        self.initial_rho = initial_rho
        self.increment = increment
        self.scale_tol = scale_tol
        self.inversion_tol = inversion_tol
        self.refine_frac = refine_frac
        self.warmup_frac = warmup_frac
        self.rho = initial_rho
        self.forced_advances = 0

    def rho(self, step, total, metrics=None):
        progress = step / total
        if progress < self.warmup_frac:
            self.rho = self.initial_rho
        elif progress >= self.refine_frac:
            self.rho = 1.0
        else:
            if metrics is not None:
                stable = (
                    np.isfinite(metrics["energy"])
                    and metrics["stretch_median"] <= 1.0 + self.scale_tol
                    and metrics["inversion"] <= self.inversion_tol
                )
                if stable:
                    self.rho = min(1.0, self.rho + self.increment)
            # floor: guarantee rho reaches 1 by refine_frac regardless of the feedback
            floor = self.initial_rho + (1.0 - self.initial_rho) * max(
                0.0, min(1.0, (progress - self.warmup_frac) / (self.refine_frac - self.warmup_frac))
            )
            if floor > self.rho:
                self.rho = floor
                self.forced_advances += 1
        return self.rho


def make_schedule(name, **kwargs):
    if name == "linear":
        return LinearSchedule(refine_frac=1.0)
    if name == "fixed":
        return LinearSchedule(refine_frac=kwargs.get("refine_frac", 0.8))
    if name == "adaptive":
        return AdaptiveSchedule(**kwargs)
    raise ValueError(f"unknown schedule {name}")
