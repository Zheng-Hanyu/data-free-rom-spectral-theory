"""L-BFGS with a backtracking Armijo line search, written to be traced by jax.jit.

The reference implementation of the paper relies on ``jax.scipy.optimize.minimize`` with the
method ``l-bfgs-experimental-do-not-rely-on-this``, which no longer exists in current JAX,
so the solver is implemented here.
"""

import jax
import jax.numpy as jnp


def _direction(g, s, y, r, m):
    """Two-loop recursion. Empty history slots are zero and drop out of the recursion."""
    q = g
    alphas = []
    for i in range(m):
        a = r[i] * jnp.dot(s[i], q)
        alphas.append(a)
        q = q - a * y[i]
    yy = jnp.dot(y[0], y[0])
    gamma = jnp.where(yy > 0.0, jnp.dot(s[0], y[0]) / (yy + 1e-30), 1.0)
    z = gamma * q
    for i in range(m - 1, -1, -1):
        b = r[i] * jnp.dot(y[i], z)
        z = z + s[i] * (alphas[i] - b)
    return -z


def lbfgs(fun, x0, maxiter=200, m=10, c1=1e-4, maxls=25, gtol=1e-6, ftol=1e-9):
    """Minimise ``fun`` from ``x0``. Returns (x, f, g, status, iterations).

    status 0 = iteration limit, 1 = converged, 2 = line search failed.
    """
    vg = jax.value_and_grad(fun)
    x0 = jnp.asarray(x0)
    f0, g0 = vg(x0)
    s0 = jnp.zeros((m, x0.size), dtype=x0.dtype)
    y0 = jnp.zeros((m, x0.size), dtype=x0.dtype)
    r0 = jnp.zeros((m,), dtype=x0.dtype)

    def cond(c):
        return jnp.logical_and(c[6] < maxiter, c[7] == 0)

    def body(c):
        x, f, g, s, y, r, it, _ = c
        d = _direction(g, s, y, r, m)
        d = jnp.where(jnp.dot(g, d) >= 0.0, -g, d)
        gd = jnp.dot(g, d)
        a0 = jnp.where(it == 0, jnp.minimum(1.0, 1.0 / (jnp.linalg.norm(g) + 1e-30)), 1.0)

        def ls_cond(ls):
            return jnp.logical_and(ls[1] < maxls, jnp.logical_not(ls[2]))

        def ls_body(ls):
            a, i, _ = ls
            fn, _ = vg(x + a * d)
            ok = jnp.isfinite(fn) & (fn <= f + c1 * a * gd)
            return (jnp.where(ok, a, 0.5 * a), i + 1, ok)

        a, _, ok = jax.lax.while_loop(ls_cond, ls_body, (a0, jnp.int32(0), jnp.bool_(False)))
        xn = x + a * d
        fn, gn = vg(xn)

        sk, yk = xn - x, gn - g
        sy = jnp.dot(sk, yk)
        accept = sy > 1e-30
        s_new = jnp.where(accept, jnp.concatenate([sk[None], s[:-1]], 0), s)
        y_new = jnp.where(accept, jnp.concatenate([yk[None], y[:-1]], 0), y)
        r_new = jnp.where(accept, jnp.concatenate([jnp.array([1.0 / (sy + 1e-30)]), r[:-1]], 0), r)

        converged = jnp.logical_or(
            jnp.max(jnp.abs(gn)) < gtol,
            jnp.abs(f - fn) < ftol * jnp.maximum(1.0, jnp.abs(f)),
        )
        status = jnp.where(ok, jnp.where(converged, jnp.int32(1), jnp.int32(0)), jnp.int32(2))
        return (jnp.where(ok, xn, x), jnp.where(ok, fn, f), jnp.where(ok, gn, g),
                s_new, y_new, r_new, it + 1, status)

    x, f, g, _, _, _, it, status = jax.lax.while_loop(
        cond, body, (x0, f0, g0, s0, y0, r0, jnp.int32(0), jnp.int32(0))
    )
    return x, f, g, status, it


def newton_minimize(fun, x0, maxiter=30, gtol=1e-9, ftol=1e-12, maxls=30, c1=1e-4,
                    damp=1e-10):
    """Modified Newton with the exact Hessian, for the tiny reduced problem (d <= ~64).

    The reduced proximal problem is d-dimensional, so the d x d Hessian costs only d
    Hessian-vector products, while L-BFGS needs many more iterations on the same landscape.
    Negative eigenvalues are clamped, which keeps every step a descent direction.
    """
    grad = jax.grad(fun)
    vg = jax.value_and_grad(fun)
    x0 = jnp.asarray(x0)
    f0, g0 = vg(x0)
    eye = jnp.eye(x0.size, dtype=x0.dtype)

    def hessian(x):
        hv = lambda v: jax.jvp(grad, (x,), (v,))[1]
        return jax.vmap(hv)(eye)

    def cond(c):
        return jnp.logical_and(c[3] < maxiter, c[4] == 0)

    def body(c):
        x, f, g, it, _ = c
        H = hessian(x)
        H = 0.5 * (H + H.T)
        w, V = jnp.linalg.eigh(H)
        scale = jnp.maximum(jnp.max(jnp.abs(w)), 1.0)
        w = jnp.maximum(w, damp * scale)
        d = -(V @ ((V.T @ g) / w))
        gd = jnp.dot(g, d)

        def ls_cond(ls):
            return jnp.logical_and(ls[1] < maxls, jnp.logical_not(ls[2]))

        def ls_body(ls):
            a, i, _ = ls
            fn, _ = vg(x + a * d)
            ok = jnp.isfinite(fn) & (fn <= f + c1 * a * gd)
            return (jnp.where(ok, a, 0.5 * a), i + 1, ok)

        a, _, ok = jax.lax.while_loop(ls_cond, ls_body, (1.0, jnp.int32(0), jnp.bool_(False)))
        xn = x + a * d
        fn, gn = vg(xn)
        converged = jnp.logical_or(
            jnp.max(jnp.abs(gn)) < gtol,
            jnp.abs(f - fn) < ftol * jnp.maximum(1.0, jnp.abs(f)),
        )
        status = jnp.where(ok, jnp.where(converged, jnp.int32(1), jnp.int32(0)), jnp.int32(2))
        return (jnp.where(ok, xn, x), jnp.where(ok, fn, f), jnp.where(ok, gn, g),
                it + 1, status)

    x, f, g, it, status = jax.lax.while_loop(
        cond, body, (x0, f0, g0, jnp.int32(0), jnp.int32(0))
    )
    return x, f, g, status, it
