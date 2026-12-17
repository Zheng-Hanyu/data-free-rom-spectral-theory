"""Proximal (variational) implicit Euler, in the full space or inside a subspace.

    z_{t+1} = argmin_z  0.5 |decode(z) - q_inertial|_M^2 + h^2 E_pot(decode(z))
    q_inertial = 2 q_t - q_{t-1}

With ``decode = identity`` this is the full-order simulator; with a learned decoder or a
linear modal basis it is the reduced-order simulator. The two-state position form is used,
so no velocities are stored.
"""

import jax
import jax.numpy as jnp

from .lbfgs import lbfgs, newton_minimize


def make_stepper(system, decode, h=0.05, maxiter=200, m=10, solver="lbfgs"):
    """Returns a jitted ``step(z_t, z_tm1, q_t, q_tm1, ext_force) -> (z, q, status, iters)``.

    The inertial target ``2 q_t - q_tm1`` is formed in the full space, while the optimiser is
    started from the latent extrapolation ``2 z_t - z_tm1``.
    """
    mass = system.mass_free

    def objective(z, q_in, ext_force):
        q = decode(z)
        return 0.5 * jnp.sum(mass * (q - q_in) ** 2) + h**2 * system.potential_energy(q, ext_force)

    @jax.jit
    def step(z_t, z_tm1, q_t, q_tm1, ext_force):
        q_in = 2.0 * q_t - q_tm1
        z_init = 2.0 * z_t - z_tm1
        obj = lambda zz: objective(zz, q_in, ext_force)
        if solver == "newton":
            z_new, _, _, status, it = newton_minimize(obj, z_init, maxiter=maxiter)
        else:
            z_new, _, _, status, it = lbfgs(obj, z_init, maxiter=maxiter, m=m)
        return z_new, decode(z_new), status, it

    return step


def rollout(step, z0, q0, n_steps, ext_force, callback=None):
    """Integrate n_steps. ``ext_force`` is an array or a callable ``i -> array``."""
    z_t, z_tm1 = z0, z0
    q_t, q_tm1 = q0, q0
    zs, qs, statuses = [z_t], [q_t], []
    for i in range(n_steps):
        f = ext_force(i) if callable(ext_force) else ext_force
        z_t, q_new, status, it = step(z_t, z_tm1, q_t, q_tm1, f)
        z_tm1, q_tm1, q_t = z_tm1, q_t, q_new
        zs.append(z_t)
        qs.append(q_t)
        statuses.append((int(status), int(it)))
        if callback is not None:
            callback(i, z_t, q_t)
    return zs, qs, statuses


def settle(system, q0, n_steps, h=0.05, maxiter=150):
    """Run the full-order proximal integrator to obtain a low-energy seed configuration.

    Minimising the potential energy directly is not safe for systems with a free body (the
    energy is unbounded below), whereas the proximal step keeps the iterate close to the
    previous state.
    """
    step = make_stepper(system, identity_decode, h=h, maxiter=maxiter)
    f = system.zero_force
    q_t, q_tm1 = q0, q0
    for _ in range(n_steps):
        _, q_new, _, _ = step(q_t, q_tm1, q_t, q_tm1, f)
        q_tm1, q_t = q_t, q_new
    return q_t


def identity_decode(q):
    return q
