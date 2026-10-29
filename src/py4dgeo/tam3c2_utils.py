"""Shared helpers for the TAM3C2 family of algorithms.

This module holds everything the time-adaptive methods need that is not itself
an algorithm: corepoint normal hygiene, timestamped point cloud IO and corepoint
sampling.

It used to also carry a sphere-neighborhood roughness / LoD95 estimator, the one
the published TAM3C2 evaluation reported its ``Mean LOD`` from. That estimator is
gone: it re-derived its own normals, its own neighborhood (a sphere) and its own
N, none of which matched the cylinder M3C2 actually measured the distance in, so
the LoD it produced did not belong to the distance it was compared against. All
LoD now comes from the cylinder - either ``uncertainty['lodetection']`` or the
variance-component correction in :mod:`py4dgeo.tam3c2_lod` built on top of it.

It deliberately depends only on ``py4dgeo`` core, never on
:mod:`py4dgeo.tam3c2`, :mod:`py4dgeo.tam3c2_ici` or :mod:`py4dgeo.tabaseline`,
so those three can all import from here without a cycle.
"""

import logging
import os
import re
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

import py4dgeo
from py4dgeo.epoch import Epoch

logger = logging.getLogger("py4dgeo")


def clean_corepoint_normals(
    epoch,
    corepoints,
    normal_radii,
    orientation_vector,
    min_points=3,
    unit_atol=1e-6,
    verbose=False,
):
    """Compute normals via py4dgeo and NaN-out corepoints the C++ side never wrote.

    ``py4dgeo.M3C2.directions()`` -> C++ ``compute_multiscale_directions``
    allocates its output buffer without zero-initializing it. A corepoint
    whose largest candidate ``normal_radii`` sphere has too few points for a
    well-conditioned PCA never gets its row written (the write condition
    ``planarity > highest_planarity`` starts at 0.0 and is never satisfied
    when planarity comes out NaN or exactly 0), so that row silently keeps
    whatever was already in memory - reproducible only as long as the
    process's allocation history doesn't change. This makes such corepoints
    an explicit, deterministic NaN instead, using two independent checks:
    a geometric one (point count in the largest sphere) and a numerical
    safety net (result must be a unit vector; memory reuse can otherwise
    leave a valid-looking leftover vector that the geometric check misses).

    :return: ``(normals, invalid_mask)`` - ``normals`` has invalid rows set
        to NaN; ``invalid_mask`` is the boolean mask of those rows.
    """
    radii = list(normal_radii) if np.iterable(normal_radii) else [float(normal_radii)]
    corepoints = np.asarray(corepoints, dtype=float)

    m3c2 = py4dgeo.M3C2(
        epochs=(epoch, epoch),
        corepoints=corepoints,
        normal_radii=radii,
        orientation_vector=orientation_vector,
        cloud_for_normals=epoch,
    )
    normals = np.asarray(m3c2.directions(), dtype=float).copy()

    tree = cKDTree(epoch.cloud)
    n_nb = np.asarray(
        tree.query_ball_point(corepoints, r=max(radii), return_length=True)
    )
    bad_geom = n_nb < min_points
    bad_norm = ~np.isclose(np.linalg.norm(normals, axis=1), 1.0, atol=unit_atol)
    invalid = bad_geom | bad_norm
    normals[invalid] = np.nan

    if verbose:
        n_cp = len(corepoints)
        n_invalid = int(invalid.sum())
        print(
            f"clean_corepoint_normals: {n_invalid}/{n_cp} "
            f"({100 * n_invalid / n_cp:.1f}%) corepoints invalidated -> NaN "
            f"(geom<{min_points}pts: {int(bad_geom.sum())}, "
            f"non-unit safety-net: {int(bad_norm.sum())}, "
            f"overlap: {int((bad_geom & bad_norm).sum())})"
        )

    return normals, invalid


# Match YYMMDD or YYMMDD_HHMMSS in a filename
_TS_RE = re.compile(r"(?P<date>\d{6})(?:[_-](?P<time>\d{6}))?")


def _parse_timestamp_from_filename(filename: str) -> Optional[datetime]:
    """Parse a YYMMDD or YYMMDD_HHMMSS timestamp from a filename.

    A day field of ``00`` is read as the first of the month. Survey archives
    routinely use it for a campaign that is dated only to the month (the MSM
    Bay series has ``150600_..._airborn_...``); rejecting it would drop the
    whole epoch from the time series without a word.
    """
    base = os.path.basename(filename)
    m = _TS_RE.search(base)
    if not m:
        return None
    d = m.group("date")
    t = m.group("time")
    try:
        year = 2000 + int(d[0:2])
        month = int(d[2:4])
        day = int(d[4:6]) or 1
        if t:
            return datetime(year, month, day, int(t[0:2]), int(t[2:4]), int(t[4:6]))
        return datetime(year, month, day)
    except ValueError:
        return None


def read_epochs_from_folder(
    folder: str,
    suffixes: Tuple[str, ...] = (".las", ".laz", ".xyz"),
    xyz_kwargs: Optional[dict] = None,
    las_kwargs: Optional[dict] = None,
) -> List[Epoch]:
    """Read every point cloud in ``folder`` whose filename carries a timestamp.

    File extensions ``.las``/``.laz`` are read via ``py4dgeo.read_from_las``,
    ``.xyz`` via ``py4dgeo.read_from_xyz``. The parsed timestamp is set on
    each Epoch. Epochs are returned sorted by timestamp.
    """
    xyz_kwargs = xyz_kwargs or {}
    las_kwargs = las_kwargs or {}

    files = sorted(
        f for f in os.listdir(folder) if f.lower().endswith(suffixes)
    )
    epochs: List[Epoch] = []
    for fn in files:
        ts = _parse_timestamp_from_filename(fn)
        if ts is None:
            logger.info("Skipping (no timestamp in filename): %s", fn)
            continue
        path = os.path.join(folder, fn)
        try:
            if fn.lower().endswith((".las", ".laz")):
                epoch = py4dgeo.read_from_las(path, **las_kwargs)
            else:
                epoch = py4dgeo.read_from_xyz(path, **xyz_kwargs)
        except Exception as ex:  # noqa: BLE001
            logger.warning("Failed to read %s: %s", fn, ex)
            continue
        epoch.timestamp = ts
        epochs.append(epoch)

    epochs.sort(key=lambda e: e.timestamp)
    return epochs


def extract_reference_and_others(
    epochs: List[Epoch], reference_timestamp: datetime
) -> Tuple[Epoch, List[Epoch]]:
    """Split an epoch list into ``(reference_epoch, other_epochs_sorted)``."""
    sorted_eps = sorted(epochs, key=lambda e: e.timestamp)
    ref = next(
        (e for e in sorted_eps if e.timestamp == reference_timestamp), None
    )
    if ref is None:
        raise ValueError(
            f"Reference epoch with timestamp {reference_timestamp} not found."
        )
    others = [e for e in sorted_eps if e is not ref]
    return ref, others


def sample_corepoints(
    epoch: Epoch,
    method: str = "voxel",
    voxel_size: float = 1.0,
    n_samples: Optional[int] = None,
    seed: int = 0,
) -> np.ndarray:
    """Sample corepoints from an Epoch.

    method
    ------
    ``"voxel"``
        Voxel down-sampling. Returns the centroid of points in each non-empty
        voxel of size ``voxel_size``. The centroids are synthetic points that
        need not lie on the surface.
    ``"voxel_point"``
        Same voxel grid, but each voxel contributes the **real point closest
        to its centroid** instead of the centroid itself. This is what the
        published TAM3C2 evaluation used, and it matters wherever a voxel
        straddles a step in the surface: the centroid then floats between the
        two faces while the closest real point stays on one of them.
    ``"random"``
        Random selection of ``n_samples`` points.
    """
    cloud = np.asarray(epoch.cloud, dtype=float)

    if method in ("voxel", "voxel_point"):
        coords = np.floor(cloud / float(voxel_size)).astype(np.int64)
        keys = (
            (coords[:, 0] * np.int64(73856093))
            ^ (coords[:, 1] * np.int64(19349663))
            ^ (coords[:, 2] * np.int64(83492791))
        )
        # Voxels are ordered by hash key (the order earlier results were produced
        # in); the voxel coordinates break ties so that two voxels whose keys
        # collide are still kept apart instead of being averaged into one point.
        order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0], keys))
        sorted_ids = np.column_stack([keys[order], coords[order]])
        split = np.flatnonzero(np.any(np.diff(sorted_ids, axis=0) != 0, axis=1)) + 1
        groups = np.split(cloud[order], split)
        if method == "voxel":
            return np.stack([g.mean(axis=0) for g in groups])
        picked = []
        for g in groups:
            centroid = g.mean(axis=0)
            offsets = g - centroid
            d2 = np.einsum("ij,ij->i", offsets, offsets)
            picked.append(g[int(np.argmin(d2))])
        return np.stack(picked)

    if method == "random":
        rng = np.random.default_rng(seed)
        n = n_samples if n_samples is not None else len(cloud)
        n = min(n, len(cloud))
        idx = rng.choice(len(cloud), size=n, replace=False)
        return cloud[idx]

    raise ValueError(f"Unknown corepoint sampling method: {method!r}")


def cache_tag(length=8, **params):
    """Short deterministic fingerprint of the parameters a cached result depends on.

    Notebooks cache expensive per-method results in files named after their
    configuration. Spelling every parameter into the filename is unreadable and,
    worse, easy to leave incomplete - and a cache key that misses a parameter
    silently returns the *previous* parameter's numbers on the next run. Pass
    every value that changes the numbers here instead and put the returned tag in
    the filename: change any one of them and you get a different file.

    ``params`` values may be numbers, strings, bools, ``None``, datetimes, or
    (nested) sequences of those. Key order does not matter.

    >>> cache_tag(rp=3, cyl=0.5) == cache_tag(cyl=0.5, rp=3)
    True
    """
    import hashlib

    def canon(v):
        if isinstance(v, bool) or v is None:
            return repr(v)
        if isinstance(v, (int, np.integer)):
            return repr(int(v))
        if isinstance(v, (float, np.floating)):
            # 17 significant digits round-trips a float64 exactly
            return repr(float(v))
        if isinstance(v, (list, tuple, np.ndarray)):
            return "[" + ",".join(canon(x) for x in np.asarray(v).ravel().tolist()) + "]"
        if isinstance(v, datetime):
            return v.isoformat()
        return str(v)

    blob = ";".join(f"{k}={canon(params[k])}" for k in sorted(params))
    return "p" + hashlib.blake2b(blob.encode("utf-8"),
                                 digest_size=8).hexdigest()[:int(length)]


__all__ = [
    "clean_corepoint_normals",
    "read_epochs_from_folder",
    "extract_reference_and_others",
    "sample_corepoints",
    "cache_tag",
]
