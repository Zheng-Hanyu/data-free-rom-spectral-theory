"""Procedural mesh generation. No external mesh files are used anywhere in this project."""

import numpy as np

_KUHN = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 4, 5, 7), (0, 4, 6, 7), (0, 2, 3, 7), (0, 2, 6, 7)]


def grid_2d(nx, ny, lx, ly):
    """Structured grid of nx*ny vertices on [0,lx]x[0,ly], two CCW triangles per quad."""
    xs = np.linspace(0.0, lx, nx)
    ys = np.linspace(0.0, ly, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel()], axis=1)

    def vid(i, j):
        return i * ny + j

    F = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            F.append((a, b, c))
            F.append((a, c, d))
    return V, np.asarray(F, dtype=np.int32)


def grid_3d(nx, ny, nz, lx, ly, lz):
    """Structured hex grid of nx*ny*nz vertices, six tets per hex (Kuhn subdivision).

    The Kuhn subdivision uses the same main diagonal in every hex, so the mesh is
    conforming across cell boundaries.
    """
    xs = np.linspace(0.0, lx, nx)
    ys = np.linspace(0.0, ly, ny)
    zs = np.linspace(0.0, lz, nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    def vid(i, j, k):
        return (i * ny + j) * nz + k

    T = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                for tet in _KUHN:
                    T.append([vid(i + (v & 1), j + ((v >> 1) & 1), k + ((v >> 2) & 1)) for v in tet])
    return V, fix_tet_orientation(V, np.asarray(T, dtype=np.int32))


def tet_signed_volumes(V, T):
    a, b, c, d = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]], V[T[:, 3]]
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0


def fix_tet_orientation(V, T):
    """Flip tets with negative signed volume so every element has positive volume."""
    T = T.copy()
    neg = tet_signed_volumes(V, T) < 0
    T[neg] = T[neg][:, [0, 2, 1, 3]]
    return T


def tet_boundary_faces(T):
    """Surface triangles of a tet mesh (faces that belong to exactly one tet)."""
    faces = np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]])
    key = np.sort(faces, axis=1)
    _, idx, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[idx[counts == 1]]


def interior_edges(F):
    """Edge adjacency for a consistently oriented triangle mesh.

    Returns (ei, ej, ek, el, t1, t2) such that the two triangles sharing an
    interior edge can be written as (ei, ej, ek) and (ej, ei, el).
    """
    edge_map = {}
    for t, (a, b, c) in enumerate(F):
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            edge_map.setdefault((min(i, j), max(i, j)), []).append((i, j, k, t))

    ei, ej, ek, el, t1, t2 = [], [], [], [], [], []
    for lst in edge_map.values():
        if len(lst) != 2:
            continue
        (i1, j1, k1, ta), (_, _, k2, tb) = lst
        ei.append(i1)
        ej.append(j1)
        ek.append(k1)
        el.append(k2)
        t1.append(ta)
        t2.append(tb)
    return [np.asarray(a, dtype=np.int32) for a in (ei, ej, ek, el, t1, t2)]


def triangle_areas(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
