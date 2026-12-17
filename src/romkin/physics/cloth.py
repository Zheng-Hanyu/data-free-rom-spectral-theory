"""Cloth pinned at four corners with a free rigid sphere resting on it.

Energy = StVK membrane stretch + discrete-shell bending + gravity + sphere contact penalty.
The sphere centre is part of the state vector, so the learned subspace encodes the cloth
shape and the ball position jointly, as in the paper's Figure 1.
"""

import numpy as np
import jax
import jax.numpy as jnp

from ..config import DTYPE

from .base import System
from .mesh import grid_2d, interior_edges, triangle_areas

_EPS = 1e-8


class ClothSystem(System):
    def __init__(self, V_rest, F, mu, lam, k_bend, density, fixed_mask, init_pos=None,
                 ball_center=(0.0, 0.0, 0.0), ball_radius=0.15, ball_mass=1.0,
                 gravity=(0.0, -9.8, 0.0), contact_weight=1.0e3, side_weight=1.0e4,
                 wall_weight=1.0e4, half_extent=0.5, param=None, name="cloth_ball"):
        V_rest = np.asarray(V_rest, dtype=np.float64)
        F = np.asarray(F, dtype=np.int32)
        self.dim = 3
        self.n_v = len(V_rest)
        self.F = jnp.asarray(F)
        self.mu, self.lam, self.k_bend = float(mu), float(lam), float(k_bend)
        self.ball_radius = float(ball_radius)
        self.contact_weight = float(contact_weight)
        self.side_weight = float(side_weight)
        self.wall_weight = float(wall_weight)
        self.half_extent = float(half_extent)

        # membrane: constant-strain triangles. The 2D parameterisation is either supplied
        # (a flat sheet with known (u, v)) or built from a local frame of each rest triangle.
        if param is None:
            p0 = V_rest[F[:, 0]]
            e1 = V_rest[F[:, 1]] - p0
            e1n = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
            nrm = np.cross(e1, V_rest[F[:, 2]] - p0)
            nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
            e2n = np.cross(nrm, e1n)
            local = np.stack([(V_rest[F[:, i]] - p0) @ np.stack([e1n, e2n], axis=-1)
                              for i in range(3)], axis=1)          # (E, 3, 2)
            Dm = np.transpose(local[:, 1:, :], (0, 2, 1))           # (E, 2, 2)
        else:
            param = np.asarray(param, dtype=np.float64)
            Dm = np.stack([param[F[:, 1]] - param[F[:, 0]],
                           param[F[:, 2]] - param[F[:, 0]]], axis=-1)
        self.Bm = jnp.asarray(np.linalg.inv(Dm), dtype=DTYPE)
        A = triangle_areas(V_rest, F)
        self.A = jnp.asarray(A, dtype=DTYPE)

        # bending: one dihedral angle per interior edge
        ei, ej, ek, el, t1, t2 = interior_edges(F)
        self.ei, self.ej, self.ek, self.el = (jnp.asarray(a) for a in (ei, ej, ek, el))
        edge = V_rest[ej] - V_rest[ei]
        self.edge_len2 = jnp.asarray(np.sum(edge * edge, axis=1), dtype=DTYPE)
        self.A12 = jnp.asarray(A[t1] + A[t2], dtype=DTYPE)
        self.theta0 = jnp.asarray(self._dihedral(jnp.asarray(V_rest, dtype=DTYPE)), dtype=DTYPE)

        m_v = np.zeros(self.n_v)
        for i in range(3):
            np.add.at(m_v, F[:, i], density * A / 3.0)
        mass_full = np.concatenate([np.repeat(m_v, 3), np.full(3, ball_mass)])

        if init_pos is None:
            init_pos = V_rest
        init_state = np.concatenate([np.asarray(init_pos).ravel(), np.asarray(ball_center, dtype=np.float64)])
        self._rest_pos = V_rest

        super().__init__(init_state, fixed_mask, mass_full, name)
        g = np.asarray(gravity, dtype=np.float64)
        self.g_dof = jnp.asarray(np.concatenate([np.tile(g, self.n_v), g]) * mass_full,
                                 dtype=DTYPE)
        self.faces = jnp.asarray(F)

        # mean rest normal, used by the inversion diagnostic
        tri = V_rest[F]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.rest_normal = jnp.asarray(nrm.sum(axis=0) / np.linalg.norm(nrm.sum(axis=0)),
                                       dtype=DTYPE)

    # -- pieces ----------------------------------------------------------------
    def _dihedral(self, pos):
        xi, xj = pos[self.ei], pos[self.ej]
        e = xj - xi
        n1 = jnp.cross(e, pos[self.ek] - xi)
        n2 = jnp.cross(-e, pos[self.el] - xj)
        n1 = n1 / (jnp.linalg.norm(n1, axis=1, keepdims=True) + _EPS)
        n2 = n2 / (jnp.linalg.norm(n2, axis=1, keepdims=True) + _EPS)
        cos = jnp.sum(n1 * n2, axis=1)
        sin = jnp.sum(jnp.cross(n1, n2) * e, axis=1) / (jnp.linalg.norm(e, axis=1) + _EPS)
        return jnp.arctan2(sin, cos)

    def energy_full(self, x, ext_force):
        pos = x[: 3 * self.n_v].reshape(self.n_v, 3)
        c = x[3 * self.n_v:]

        d = pos[self.F]
        Ds = jnp.transpose(d[:, 1:, :] - d[:, :1, :], (0, 2, 1))       # (E, 3, 2)
        Fm = Ds @ self.Bm
        C = jnp.transpose(Fm, (0, 2, 1)) @ Fm                          # (E, 2, 2)
        S = 0.5 * (C - jnp.eye(2))
        psi = self.mu * jnp.sum(S * S, axis=(1, 2)) + 0.5 * self.lam * jnp.trace(S, axis1=1, axis2=2) ** 2
        e_stretch = jnp.sum(self.A * psi)

        theta = self._dihedral(pos)
        e_bend = jnp.sum(self.k_bend * (theta - self.theta0) ** 2 * self.edge_len2 / self.A12)

        dist = jnp.linalg.norm(pos - c[None, :], axis=1)
        pen = jnp.minimum(dist - self.ball_radius, 0.0)
        e_contact = self.contact_weight * jnp.sum(pen**2)

        # Local one-sided constraint: the ball may not pass through the cloth. It is weighted
        # by the lateral distance to the nearest cloth vertex, so it vanishes once the ball
        # has left the sheet. Without it the energy is unbounded below, because a ball that
        # tunnels through keeps falling.
        dxz2 = (pos[:, 0] - c[0]) ** 2 + (pos[:, 2] - c[2]) ** 2
        w = jax.nn.softmax(-dxz2 / 0.01)
        y_cloth = jnp.sum(w * pos[:, 1])
        near = jnp.exp(-jnp.min(dxz2) / (2.0 * self.ball_radius**2))
        e_side = self.side_weight * jnp.maximum(y_cloth - c[1] + 0.02, 0.0) ** 2 * near

        # Soft wall keeping the ball on the sheet, so it cannot roll off and drift away.
        half = self.half_extent - self.ball_radius
        excess = (jnp.maximum(jnp.abs(c[0]) - half, 0.0) ** 2
                  + jnp.maximum(jnp.abs(c[2]) - half, 0.0) ** 2)
        e_wall = self.wall_weight * excess

        return (e_stretch + e_bend - jnp.sum(self.g_dof * x)
                + e_contact + e_side + e_wall) - jnp.sum(ext_force * x)

    # -- diagnostics -----------------------------------------------------------
    def inversion_rate(self, q):
        """Fraction of cloth triangles that are degenerate or flipped (negative area)."""
        pos = self.positions(q)
        d = pos[self.F]
        area = 0.5 * jnp.sum(jnp.cross(d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]) * self.rest_normal, axis=1)
        return jnp.mean(area <= 0.0)

    def vertex_strain(self, q):
        """Per-vertex membrane stretch, averaged from the adjacent triangles."""
        pos = self.positions(q)
        d = pos[self.F]
        Ds = jnp.transpose(d[:, 1:, :] - d[:, :1, :], (0, 2, 1))
        Fm = Ds @ self.Bm
        S = 0.5 * (jnp.transpose(Fm, (0, 2, 1)) @ Fm - jnp.eye(2))
        per_elem = jnp.sqrt(jnp.sum(S * S, axis=(1, 2)))
        acc = jnp.zeros(self.n_v)
        cnt = jnp.zeros(self.n_v)
        for i in range(3):
            acc = acc.at[self.F[:, i]].add(per_elem)
            cnt = cnt.at[self.F[:, i]].add(1.0)
        return acc / jnp.maximum(cnt, 1.0)

    # -- visualization ---------------------------------------------------------
    def positions(self, q):
        return self.to_full(q)[: 3 * self.n_v].reshape(self.n_v, 3)

    def ball_center(self, q):
        return self.to_full(q)[3 * self.n_v:]

    def rest_positions(self):
        return jnp.asarray(self._rest_pos, dtype=DTYPE)


def cloth_ball(n=25, size=1.0, mu=1.0e2, lam=1.0e2, k_bend=1.0e-1, density=1.0,
               ball_radius=0.15, ball_mass=0.5, gravity=(0.0, -9.8, 0.0),
               contact_weight=1.0e3, side_weight=1.0e4, wall_weight=1.0e4,
               name="cloth_ball"):
    """Square cloth in the xz-plane, pinned at its four corners, with a sphere above it."""
    V2, F = grid_2d(n, n, size, size)
    V = np.stack([V2[:, 0] - size / 2, np.zeros(len(V2)), V2[:, 1] - size / 2], axis=1)

    fixed_v = np.zeros(len(V), dtype=bool)
    for i, j in ((0, 0), (n - 1, 0), (0, n - 1), (n - 1, n - 1)):
        fixed_v[i * n + j] = True
    fixed_mask = np.concatenate([np.repeat(fixed_v, 3), np.zeros(3, dtype=bool)])

    ball_center = np.array([0.0, ball_radius + 0.02, 0.0])
    sys = ClothSystem(V, F, mu, lam, k_bend, density, fixed_mask,
                      ball_center=ball_center, ball_radius=ball_radius, ball_mass=ball_mass,
                      gravity=gravity, contact_weight=contact_weight,
                      side_weight=side_weight, wall_weight=wall_weight,
                      half_extent=0.5 * size, param=V2, name=name)
    return sys
