"""Ray-cast ground truth on the simulation_test2 height-field meshes.

M3C2 measures along the surface normal, the mesh gives the vertical displacement dz; on a slope of
angle beta the two differ by 1/cos(beta).  This module computes the along-normal truth instead:

1. normal n* at a core point = smallest eigenvector of the PCA of all reference-mesh vertices within
   ``NORMAL_RADIUS``, oriented upwards - the same scale as the M3C2 normal radius;
2. intersect the ray ``p + t n*`` with the target mesh, ``|t| <= MAX_DISTANCE``, take the |t| closest
   to zero;
3. ``GT_n = t_target - t_reference``.

The four scene blocks are regular 512 x 512 height fields, so the intersection is done on the grid
with the exact triangle diagonal of every cell instead of a general mesh ray caster (which is what
``VALIDATE_WITH_TRIMESH`` in old_analysis/simulation2_reference_normal.ipynb checks against).

Single implementation shared by ``old_analysis/simulation2_reference_normal.ipynb`` (benchmark 2 truth) and
``build_design_gt.py`` (benchmark 3 suite).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

MESH_DIR = Path(r"C:\rsa\research_proj\blender_project\simulation_test2\data\sceneparts\simulation_test2")
CACHE_DIR = Path(__file__).resolve().parent / "mesh_cache_simulation_test2"

N_BLOCK_VERT = 262144          # 512 x 512 vertices per object
GRID = 512
N_FRAMES = 61

NORMAL_RADIUS = 1.0      # benchmark2 NORMAL_RADIUS
MAX_DISTANCE = 10.0      # benchmark2 MAX_DISTANCE
T_STEP = 0.01            # sampling step along the ray [m] before bisection
ZERO_EPS = 1e-4          # |ray height - mesh height| treated as a hit at that sample [m]; OBJ coordinates
                         # have 6 decimals, so on steep slopes a vertex sits ~1e-5 m off the interpolated
                         # grid surface and a tighter epsilon misses the on-surface root at t = 0
ORIENT = np.array([0.0, 0.0, 1.0])

BLOCK_NAMES = ("mountain", "dune", "weathering", "static")   # order of the four vertex blocks


# ---------------------------------------------------------------- mesh access
def _obj_bytes(frame: int) -> bytes:
    return (MESH_DIR / f"simulation_test2{frame:04d}.obj").read_bytes()


def _vertices(data: bytes) -> np.ndarray:
    lines = [ln[2:] for ln in data.split(b"\n") if ln.startswith(b"v ")]
    return np.array(b" ".join(lines).split(), dtype=np.float64).reshape(-1, 3)


def _load_template():
    """xy of every vertex and, per grid cell, which diagonal the two triangles share."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / "template.npz"
    if cache.exists():
        t = np.load(cache)
        return t["xy"], t["diag_main"]
    data = _obj_bytes(0)
    xy = _vertices(data)[:, :2]
    faces = np.array(re.findall(rb"^f (\d+)\S* (\d+)\S* (\d+)", data, re.M), dtype=np.int64) - 1
    k = faces[:, 0] // N_BLOCK_VERT
    loc = faces - (k * N_BLOCK_VERT)[:, None]
    ix, iy = loc // GRID, loc % GRID
    ix0, iy0 = ix.min(1), iy.min(1)
    has00 = ((ix == ix0[:, None]) & (iy == iy0[:, None])).any(1)
    has11 = ((ix == ix0[:, None] + 1) & (iy == iy0[:, None] + 1)).any(1)
    assert len(faces) == 4 * 511 * 511 * 2, len(faces)
    diag_main = np.zeros((4, 511, 511), dtype=bool)          # True: cell split along (00)-(11)
    np.logical_or.at(diag_main, (k, ix0, iy0), has00 & has11)
    np.savez_compressed(cache, xy=xy, diag_main=diag_main)
    return xy, diag_main


XY, DIAG_MAIN = _load_template()

BLOCKS = []
for _b in range(4):
    _g = XY[_b * N_BLOCK_VERT:(_b + 1) * N_BLOCK_VERT].reshape(GRID, GRID, 2)   # [ix, iy]
    _x0, _x1, _y0, _y1 = _g[0, 0, 0], _g[-1, 0, 0], _g[0, 0, 1], _g[0, -1, 1]
    _h = (_x1 - _x0) / (GRID - 1)
    assert np.allclose(_g[:, 0, 0], _x0 + _h * np.arange(GRID), atol=1e-5), "x must vary along the first index"
    assert np.allclose(_g[0, :, 1], _y0 + _h * np.arange(GRID), atol=1e-5), "y must vary along the second index"
    BLOCKS.append(dict(x0=_x0, x1=_x1, y0=_y0, y1=_y1, h=_h))


def frame_z(frame: int) -> np.ndarray:
    """Vertex z of one frame (cached); xy and vertex count are checked against the template."""
    f = CACHE_DIR / f"z_{frame:04d}.npy"
    if f.exists():
        return np.load(f).astype(np.float64)
    v = _vertices(_obj_bytes(frame))
    assert v.shape[0] == XY.shape[0] and np.array_equal(v[:, :2], XY), f"frame {frame}: xy differ from frame 0"
    np.save(f, v[:, 2].astype(np.float32))
    return v[:, 2]


def zgrid(frame: int) -> np.ndarray:
    return frame_z(frame).reshape(4, GRID, GRID)


def block_of(points: np.ndarray) -> np.ndarray:
    """Block name per point, from its xy quadrant."""
    x, y = points[:, 0], points[:, 1]
    return np.where(x < 20, np.where(y < 20, "static", "mountain"),
                    np.where(y < 20, "dune", "weathering"))


# ---------------------------------------------------------------- ray casting
def surface_z(zg: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Height of the triangulated mesh at (x, y); NaN outside the four blocks. zg: (4, 512, 512)."""
    out = np.full(x.shape, np.nan)
    for b, B in enumerate(BLOCKS):
        m = np.isnan(out) & (x >= B["x0"]) & (x <= B["x1"]) & (y >= B["y0"]) & (y <= B["y1"])
        if not m.any():
            continue
        fx, fy = (x[m] - B["x0"]) / B["h"], (y[m] - B["y0"]) / B["h"]
        ix = np.clip(np.floor(fx).astype(np.int64), 0, GRID - 2)
        iy = np.clip(np.floor(fy).astype(np.int64), 0, GRID - 2)
        u, v = fx - ix, fy - iy
        Z = zg[b]
        z00, z10, z01, z11 = Z[ix, iy], Z[ix + 1, iy], Z[ix, iy + 1], Z[ix + 1, iy + 1]
        z_main = np.where(v <= u, z00 + u * (z10 - z00) + v * (z11 - z10),
                          z00 + v * (z01 - z00) + u * (z11 - z01))
        z_anti = np.where(u + v <= 1, z00 + u * (z10 - z00) + v * (z01 - z00),
                          z11 + (1 - u) * (z01 - z11) + (1 - v) * (z10 - z11))
        out[m] = np.where(DIAG_MAIN[b, ix, iy], z_main, z_anti)
    return out


def ray_hits(zg, P, N, max_d=MAX_DISTANCE, step=T_STEP, chunk=400, n_bisect=16):
    """Signed t of the intersection of p + t n with the mesh nearest to t = 0 (|t| <= max_d), and the number of hits.

    t = 0 is an exact sample, so a point lying on the surface (also where the ray only touches it) returns 0."""
    k = int(round(max_d / step))
    t = step * np.arange(-k, k + 1)
    t_hit = np.full(len(P), np.nan)
    n_hit = np.zeros(len(P), dtype=np.int32)

    def g(pts):
        return pts[..., 2] - surface_z(zg, pts[..., 0], pts[..., 1])

    for s in range(0, len(P), chunk):
        p, n = P[s:s + chunk], N[s:s + chunk]
        G = g(p[:, None, :] + t[None, :, None] * n[:, None, :])
        zero = np.abs(G) <= ZERO_EPS
        sign = (G[:, :-1] * G[:, 1:] < 0) & ~zero[:, :-1] & ~zero[:, 1:]
        n_hit[s:s + chunk] = sign.sum(1) + zero.sum(1)
        d_sign = np.where(sign, np.minimum(np.abs(t[:-1]), np.abs(t[1:])), np.inf)
        d_zero = np.where(zero, np.abs(t), np.inf)
        rows = np.arange(len(p))
        js, jz = d_sign.argmin(1), d_zero.argmin(1)
        use_zero = np.isfinite(d_zero[rows, jz]) & (d_zero[rows, jz] <= d_sign[rows, js])
        use_sign = ~use_zero & np.isfinite(d_sign[rows, js])
        out = np.full(len(p), np.nan)
        out[use_zero] = t[jz[use_zero]]
        if use_sign.any():
            j = js[use_sign]
            a, b = t[j], t[j + 1]
            pa, na = p[use_sign], n[use_sign]
            ga = G[use_sign, j]
            for _ in range(n_bisect):
                c = 0.5 * (a + b)
                gc = g(pa + c[:, None] * na)
                left = ga * gc <= 0
                b = np.where(left, c, b)
                a, ga = np.where(left, a, c), np.where(left, ga, gc)
            out[use_sign] = 0.5 * (a + b)
        t_hit[s:s + chunk] = out
    return t_hit, n_hit


# ---------------------------------------------------------------- core points
def vertex_indices(cloud: np.ndarray, frame: int, tol: float = 1e-3) -> np.ndarray:
    """Indices of the mesh vertices the given core points were sampled from."""
    V = np.column_stack([XY, frame_z(frame)])
    dist, idx = cKDTree(V).query(np.asarray(cloud, float)[:, :3])
    assert dist.max() < tol, f"core points are not vertices of frame {frame} (max {dist.max():.2e} m)"
    return idx


def origins_at(vidx: np.ndarray, frame: int) -> np.ndarray:
    """The same vertices, taken on the surface of another frame."""
    return np.column_stack([XY[vidx], frame_z(frame)[vidx]])


def pca_normals(origins: np.ndarray, frame: int, radius: float = NORMAL_RADIUS) -> np.ndarray:
    """True surface normal at the M3C2 normal scale, from the mesh vertices of ``frame``."""
    V = np.column_stack([XY, frame_z(frame)])
    tree = cKDTree(V)
    normals = np.empty((len(origins), 3))
    for i, ids in enumerate(tree.query_ball_point(origins, radius)):
        Q = V[ids] - V[ids].mean(0)
        n = np.linalg.eigh(Q.T @ Q)[1][:, 0]
        normals[i] = n if n @ ORIENT >= 0 else -n
    return normals
