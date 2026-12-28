from py4dgeo.epoch import Epoch
from py4dgeo.m3c2 import M3C2LikeAlgorithm
from py4dgeo.util import Py4DGeoError

import numpy as np
import typing


def _nearest_epoch_order(times, center_time, max_window):
    """Epoch indices in order of increasing time difference to center_time"""
    n = len(times)
    before = int(np.searchsorted(times, center_time, side="left")) - 1
    after = before + 1

    while after < n and times[after] == center_time:
        yield after
        after += 1

    # On equal time differences, alternate between the earlier and later epoch
    last_side = None
    while before >= 0 or after < n:
        before_dt = center_time - times[before] if before >= 0 else np.inf
        after_dt = times[after] - center_time if after < n else np.inf
        if min(before_dt, after_dt) > max_window:
            return

        if np.isclose(before_dt, after_dt, rtol=0.0, atol=1e-9):
            take_before = last_side != "before"
        else:
            take_before = before_dt < after_dt
        if take_before and before_dt > max_window:
            take_before = False
        elif not take_before and after_dt > max_window:
            take_before = True

        if take_before:
            yield before
            before -= 1
            last_side = "before"
        else:
            yield after
            after += 1
            last_side = "after"


def _side_statistics(along, weights, epoch_index):
    """Mean, spread, effective number of points and variance of the mean of one side"""
    mean = float(np.sum(weights * along))
    num_samples = 1.0 / float(np.sum(weights * weights))
    variance = float(np.sum(weights * (along - mean) ** 2))
    if num_samples > 1.0:
        variance *= num_samples / (num_samples - 1.0)
    spread = float(np.sqrt(variance))
    variance_of_mean = variance / max(num_samples, 1.0)

    _, inverse = np.unique(epoch_index, return_inverse=True)
    if inverse.max() == 0:
        return mean, spread, num_samples, variance_of_mean

    # Variance components of a one-way random-effects model with the epochs as
    # groups: Var(mean) = sigma_b^2 / k_eff + sigma_w^2 / n_eff
    w_j = np.bincount(inverse, weights=weights)
    w2_j = np.bincount(inverse, weights=weights * weights)
    mean_j = np.bincount(inverse, weights=weights * along) / w_j
    ss_j = np.bincount(inverse, weights=weights * (along - mean_j[inverse]) ** 2)

    # Epochs with a single point carry no information on sigma_w^2
    multi = np.bincount(inverse) > 1
    dof_j = w_j - w2_j / w_j
    sigma_w2 = (
        float(np.sum(w_j[multi] * ss_j[multi] / dof_j[multi]) / np.sum(w_j[multi]))
        if multi.any()
        else 0.0
    )

    a = float(np.sum(w_j * (mean_j - mean) ** 2))
    c = 1.0 - float(np.sum(w_j * w_j))
    d = float(np.sum(w_j * (1.0 - w_j) * w2_j / (w_j * w_j)))
    if c <= 1e-12:
        return mean, spread, num_samples, variance_of_mean
    sigma_b2 = max((a - sigma_w2 * d) / c, 0.0)
    k_eff = 1.0 / float(np.sum(w_j * w_j))

    return mean, spread, num_samples, sigma_b2 / k_eff + sigma_w2 / num_samples


class TAM3C2(M3C2LikeAlgorithm):
    def __init__(
        self,
        epochs_timeseries: typing.List[Epoch] = None,
        normal_radii: typing.List[float] = None,
        max_window_ratio: typing.List[float] = None,
        required_points: int = 4,
        ici_kappa: float = 1.0,
        temporal_weighting: bool = True,
        sigma_ratio: float = 0.5,
        orientation_vector: np.ndarray = np.array([0, 0, 1]),
        **kwargs,
    ):
        if not epochs_timeseries:
            raise Py4DGeoError("TAM3C2 requires a list of epochs (epochs_timeseries)")
        if any(e.timestamp is None for e in epochs_timeseries):
            raise Py4DGeoError("TAM3C2 requires a timestamp for every epoch")
        if normal_radii is None or max_window_ratio is None:
            raise Py4DGeoError("TAM3C2 requires normal_radii and max_window_ratio")

        self.epochs_timeseries = sorted(epochs_timeseries, key=lambda e: e.timestamp)
        self.normal_radii = [float(r) for r in np.atleast_1d(normal_radii)]
        self.max_window_ratio = [float(r) for r in np.atleast_1d(max_window_ratio)]
        self.required_points = int(required_points)
        self.ici_kappa = float(ici_kappa)
        self.temporal_weighting = temporal_weighting
        self.sigma_ratio = float(sigma_ratio)
        self.orientation_vector = np.asarray(orientation_vector, dtype=float)

        if any(r <= 0 for r in self.normal_radii):
            raise Py4DGeoError("normal_radii must be positive")
        if any(not 0.0 < r <= 1.0 for r in self.max_window_ratio):
            raise Py4DGeoError("max_window_ratio must lie in (0, 1]")
        if self.required_points < 2:
            raise Py4DGeoError("required_points must be at least 2")
        if self.ici_kappa <= 0 or self.sigma_ratio <= 0:
            raise Py4DGeoError("ici_kappa and sigma_ratio must be positive")

        self._times = np.array(
            [e.timestamp.timestamp() for e in self.epochs_timeseries]
        )
        self._normals = None
        self._scales = None
        self._normals_key = None
        super().__init__(**kwargs)

    def _sphere_points(self, cp, ei, radius):
        epoch = self.epochs_timeseries[ei]
        pts = epoch.cloud[epoch._radius_search(cp, radius)]
        pts = pts[np.sum((pts - cp) ** 2, axis=1) <= radius * radius]
        return pts if len(pts) else None

    def _cylinder_points(self, cp, normal, ei):
        # As in the C++ implementation, the cylinder is at least as long as wide
        # and is searched in segments along its axis
        r = self.cyl_radius
        h = max(self.max_distance, r)
        n_seg = int(np.ceil(h / r))
        r_seg = np.sqrt(r * r + (h / n_seg) ** 2)
        epoch = self.epochs_timeseries[ei]
        idx = np.unique(
            np.concatenate(
                [
                    epoch._radius_search(cp + (2 * k + 1 - n_seg) / n_seg * h * normal, r_seg)
                    for k in range(n_seg)
                ]
            )
        )
        if len(idx) == 0:
            return None, None
        v = epoch.cloud[idx] - cp
        along = v @ normal
        radial_sq = np.maximum(np.einsum("ij,ij->i", v, v) - along * along, 0.0)
        inside = (radial_sq <= r * r) & (np.abs(along) <= h)
        if not inside.any():
            return None, None
        return along[inside], radial_sq[inside]

    def _compute_normals(self, ref_epoch, time_difference):
        ref_time = ref_epoch.timestamp.timestamp()
        key = (ref_time, time_difference, self.corepoints)
        if self._normals_key is not None and (
            self._normals_key[:2] == key[:2] and self._normals_key[2] is key[2]
        ):
            return

        scales = [(r, w) for r in self.normal_radii for w in self.max_window_ratio]
        n_cp = self.corepoints.shape[0]
        normals = np.full((n_cp, 3), np.nan)
        scale_idx = np.zeros(n_cp, dtype=int)
        best = np.full(n_cp, -np.inf)

        # A plane is fitted to at least required_points points
        min_points = max(3, self.required_points)

        for k, (radius, ratio) in enumerate(scales):
            max_window = time_difference * ratio
            for i, cp in enumerate(self.corepoints):
                found, total = [], 0
                for ei in _nearest_epoch_order(self._times, ref_time, max_window):
                    pts = self._sphere_points(cp, ei, radius)
                    if pts is None:
                        continue
                    found.append(pts)
                    total += len(pts)
                    if total >= self.required_points:
                        break
                if total < min_points:
                    continue
                pts = np.vstack(found)
                pts = pts - pts.mean(axis=0)
                evals, evecs = np.linalg.eigh(pts.T @ pts / len(pts))
                planarity = (
                    (evals[1] - evals[0]) / evals[2] if evals[2] > 1e-12 else 0.0
                )
                normal = evecs[:, 0]
                if normal @ self.orientation_vector < 0:
                    normal = -normal
                if planarity > best[i]:
                    best[i] = planarity
                    normals[i] = normal
                    scale_idx[i] = k

        self._normals = normals
        self._scales = [scales[k] for k in scale_idx]
        self._normals_key = key

    def _aggregate_cylinder(self, cp, normal, center_time, max_window):
        along_list, radial_list, dt_list, ei_list = [], [], [], []
        n = 0
        sum_p = sum_p2 = 0.0
        history = []

        for ei in _nearest_epoch_order(self._times, center_time, max_window):
            along, radial_sq = self._cylinder_points(cp, normal, ei)
            if along is None:
                continue

            cand_n = n + len(along)
            cand_sum = sum_p + float(along.sum())
            cand_sum2 = sum_p2 + float(along @ along)
            cand_mean = cand_sum / cand_n

            # ICI criterion: do the confidence intervals of all running means
            conflict = False
            if history and cand_n >= self.required_points:
                var = (cand_sum2 - cand_n * cand_mean * cand_mean) / (cand_n - 1)
                sigma = np.sqrt(max(var, 0.0))
                lo, hi = -np.inf, np.inf
                for m_j, n_j in history + [(cand_mean, cand_n)]:
                    half = self.ici_kappa * sigma / np.sqrt(n_j)
                    lo, hi = max(lo, m_j - half), min(hi, m_j + half)
                conflict = lo > hi

            # Below required_points, epochs are always added and the criterion
            # restarts after a conflict
            if n < self.required_points:
                if conflict:
                    history = []
            elif conflict:
                break

            history.append((cand_mean, cand_n))
            along_list.append(along)
            radial_list.append(radial_sq)
            dt_list.append(np.full(len(along), self._times[ei] - center_time))
            ei_list.append(np.full(len(along), ei))
            n, sum_p, sum_p2 = cand_n, cand_sum, cand_sum2

        if n == 0:
            return None
        return tuple(
            np.concatenate(x) for x in (along_list, radial_list, dt_list, ei_list)
        )

    def _weights(self, radial_sq, dt):
        s2 = 2.0 * self.sigma_ratio * self.sigma_ratio
        w = np.exp(-radial_sq / (self.cyl_radius * self.cyl_radius) / s2)
        window = float(np.max(np.abs(dt)))
        if self.temporal_weighting and window > 0:
            w = w * np.exp(-((dt / window) ** 2) / s2)

        # Points of the reference or target epoch itself have weight one
        w = np.where(dt == 0.0, 1.0, w)
        total = float(w.sum())
        if not np.isfinite(total) or total <= 0.0:
            return np.full(len(w), 1.0 / len(w))
        return w / total

    def directions(self):
        """The normal direction(s) to use for this algorithm."""
        if self._normals is None:
            raise Py4DGeoError(
                "TAM3C2 computes the normal directions in calculate_distances"
            )
        return self._normals

    def calculate_distances(
        self, epoch1, epoch2, searchtree: typing.Optional[str] = None
    ):
        """Calculate the distances between two epochs"""

        if self.cyl_radius is None:
            raise Py4DGeoError(
                f"{self.name} requires exactly one cylinder radius to be given as a float."
            )
        if self.corepoints is None:
            raise Py4DGeoError(f"{self.name} requires corepoints")

        for epoch in self.epochs_timeseries:
            epoch._validate_search_tree()

        # Only the timestamps of epoch1 and epoch2 are used: the points are
        # aggregated from epochs_timeseries, which need not contain the epochs
        # themselves. The time windows are relative to their time difference.
        ref_time = epoch1.timestamp.timestamp()
        tgt_time = epoch2.timestamp.timestamp()
        time_difference = abs(tgt_time - ref_time)
        if time_difference == 0.0:
            time_difference = float(self._times[-1] - self._times[0]) or 1.0

        self._compute_normals(epoch1, time_difference)

        n_cp = self.corepoints.shape[0]
        distances = np.full(n_cp, np.nan)
        uncertainties = np.full(
            n_cp,
            np.nan,
            dtype=[
                ("lodetection", "f8"),
                ("spread1", "f8"),
                ("num_samples1", "f8"),
                ("spread2", "f8"),
                ("num_samples2", "f8"),
            ],
        )

        for i, cp in enumerate(self.corepoints):
            normal = self._normals[i]
            if not np.isfinite(normal).all():
                continue
            max_window = time_difference * self._scales[i][1]

            sides = []
            for center_time in (ref_time, tgt_time):
                agg = self._aggregate_cylinder(cp, normal, center_time, max_window)
                if agg is None or len(agg[0]) < 2:
                    break
                sides.append(agg)
            if len(sides) < 2:
                continue

            (m1, s1, n1, v1), (m2, s2, n2, v2) = [
                _side_statistics(along, self._weights(radial_sq, dt), ei)
                for along, radial_sq, dt, ei in sides
            ]
            distances[i] = m2 - m1
            lodetection = 1.96 * (np.sqrt(v1 + v2) + self.registration_error)
            uncertainties[i] = (lodetection, s1, n1, s2, n2)

        return distances, uncertainties

    @property
    def name(self):
        return "TAM3C2"
