from py4dgeo.epoch import Epoch
from py4dgeo.segmentation import SpatiotemporalAnalysis
from py4dgeo.tam3c2 import TAM3C2, _nearest_epoch_order, _side_statistics
from py4dgeo.util import Py4DGeoError

import datetime
import numpy as np
import os
import pytest


def synthetic_epochs(days, change=lambda day: 0.0, num_points=1000, seed=0):
    """Epochs of a horizontal plane with a vertical change in the half x > 0"""
    rng = np.random.default_rng(seed)
    start = datetime.datetime(2024, 1, 1)
    epochs = []
    for day in days:
        xy = rng.uniform(-5, 5, size=(num_points, 2))
        z = rng.normal(0, 0.005, num_points) + np.where(xy[:, 0] > 0, change(day), 0.0)
        epochs.append(
            Epoch(
                np.column_stack([xy, z]),
                timestamp=start + datetime.timedelta(days=int(day)),
            )
        )
    return epochs


@pytest.fixture
def corepoints():
    x, y = np.meshgrid(np.arange(-3.5, 4, 1.0), np.arange(-3.5, 4, 1.0))
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])


def tam3c2(epochs, corepoints, **kwargs):
    params = dict(
        epochs_timeseries=epochs,
        corepoints=corepoints,
        cyl_radius=0.5,
        max_distance=1.0,
        normal_radii=1.0,
        max_window_ratio=0.3,
    )
    params.update(kwargs)
    return TAM3C2(**params)


@pytest.mark.parametrize("temporal_weighting", (True, False))
def test_tam3c2(corepoints, temporal_weighting):
    epochs = synthetic_epochs(range(0, 20, 2), change=lambda day: 0.1 * (day >= 10))
    algo = tam3c2(epochs, corepoints, temporal_weighting=temporal_weighting)
    distances, uncertainties = algo.calculate_distances(epochs[0], epochs[-1])

    assert distances.shape == (corepoints.shape[0],)
    assert uncertainties.shape == (corepoints.shape[0],)
    assert np.isfinite(distances).all()
    assert np.allclose(distances[corepoints[:, 0] > 0], 0.1, atol=0.01)
    assert np.allclose(distances[corepoints[:, 0] < 0], 0.0, atol=0.01)
    assert (uncertainties["lodetection"] > 0).all()
    assert (uncertainties["num_samples1"] >= 1).all()

    # Running with the same epoch at every time should yield all zeroes
    epoch = epochs[0]
    same = [Epoch(epoch.cloud, timestamp=e.timestamp) for e in epochs]
    distances, _ = tam3c2(same, corepoints).calculate_distances(same[0], same[-1])
    assert np.allclose(distances, 0)


def test_wrong_parameters(corepoints):
    epochs = synthetic_epochs(range(5))

    with pytest.raises(Py4DGeoError):
        tam3c2(None, corepoints)
    with pytest.raises(Py4DGeoError):
        tam3c2([Epoch(epochs[0].cloud)] + epochs[1:], corepoints)
    with pytest.raises(Py4DGeoError):
        tam3c2(epochs, corepoints, normal_radii=None)
    with pytest.raises(Py4DGeoError):
        tam3c2(epochs, corepoints, max_window_ratio=None)
    with pytest.raises(Py4DGeoError):
        tam3c2(epochs, corepoints, max_window_ratio=1.5)
    with pytest.raises(Py4DGeoError):
        tam3c2(epochs, corepoints, required_points=1)
    with pytest.raises(Py4DGeoError):
        tam3c2(epochs, corepoints, ici_kappa=0.0)

    # The normal directions are only available after the distance calculation
    with pytest.raises(Py4DGeoError):
        tam3c2(epochs, corepoints).directions()


def test_registration_error(corepoints):
    epochs = synthetic_epochs(range(5))
    algo = tam3c2(epochs, corepoints, registration_error=1.0)
    _, uncertainties = algo.calculate_distances(epochs[0], epochs[-1])
    assert (uncertainties["lodetection"] > 1.96).all()


def test_target_outside_series(corepoints):
    # The target epoch is not part of the time series: only its timestamp is
    # used, and the points are aggregated from the adjacent epochs
    epochs = synthetic_epochs(
        [0, 2, 4, 16, 18, 20], change=lambda day: 0.1 * (day >= 10)
    )
    target = Epoch(np.zeros((1, 3)), timestamp=datetime.datetime(2024, 1, 18, 12))
    algo = tam3c2(epochs, corepoints)
    distances, _ = algo.calculate_distances(epochs[0], target)

    assert np.isfinite(distances).all()
    assert np.allclose(distances[corepoints[:, 0] > 0], 0.1, atol=0.01)


def test_ici_stops_at_change(corepoints):
    # On the reference side, the epochs after the abrupt change on day 10 are
    # within the time window, but must not be aggregated
    epochs = synthetic_epochs(range(20), change=lambda day: 0.1 * (day >= 10))
    changed = corepoints[:, 0] > 0

    algo = tam3c2(epochs, corepoints, max_window_ratio=1.0)
    distances, _ = algo.calculate_distances(epochs[9], epochs[19])
    assert np.allclose(distances[changed], 0.1, atol=0.01)

    # Without the ICI criterion, they are aggregated and the change is diluted
    algo = tam3c2(epochs, corepoints, max_window_ratio=1.0, ici_kappa=1e6)
    distances, _ = algo.calculate_distances(epochs[9], epochs[19])
    assert (distances[changed] < 0.08).all()


def test_multiple_scales(corepoints):
    epochs = synthetic_epochs(range(10))
    algo = tam3c2(
        epochs, corepoints, normal_radii=[0.5, 1.0], max_window_ratio=[0.1, 0.3]
    )
    algo.calculate_distances(epochs[0], epochs[-1])

    directions = algo.directions()
    assert directions.shape == corepoints.shape
    assert np.allclose(np.linalg.norm(directions, axis=1), 1.0)
    assert (directions[:, 2] > 0.99).all()
    for scale in algo._scales:
        assert scale[0] in (0.5, 1.0)
        assert scale[1] in (0.1, 0.3)


def test_spatiotemporal_analysis(tmp_path, corepoints):
    epochs = synthetic_epochs(range(0, 20, 2), change=lambda day: 0.1 * (day >= 10))
    analysis = SpatiotemporalAnalysis(os.path.join(tmp_path, "tam3c2.zip"))
    analysis.reference_epoch = epochs[0]
    analysis.corepoints = corepoints
    analysis.m3c2 = tam3c2(epochs, corepoints)
    analysis.add_epochs(*epochs)

    assert analysis.distances.shape == (corepoints.shape[0], len(epochs))
    assert np.allclose(analysis.distances[:, 0], 0)


def test_nearest_epoch_order():
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    # Equal time differences alternate between the earlier and later epoch
    assert list(_nearest_epoch_order(times, 2.0, 10.0)) == [2, 1, 3, 0, 4]
    # Only epochs within the maximum time window are returned
    assert list(_nearest_epoch_order(times, 2.0, 1.0)) == [2, 1, 3]
    # The center time does not need to be an epoch time
    assert list(_nearest_epoch_order(times, 2.4, 1.0)) == [2, 3]


def test_side_statistics():
    rng = np.random.default_rng(0)
    along = rng.normal(0, 0.01, 100)
    weights = np.full(100, 0.01)

    # With a single epoch, the variance of the mean is the variance over N
    mean, spread, num_samples, variance = _side_statistics(
        along, weights, np.zeros(100)
    )
    assert np.isclose(mean, along.mean())
    assert np.isclose(num_samples, 100)
    assert np.isclose(variance, spread**2 / 100)

    # Offsets between epochs increase the variance of the mean
    epoch_index = np.repeat(np.arange(4), 25)
    offset = along + np.repeat([0.0, 0.05, -0.05, 0.1], 25)
    _, _, _, variance_offset = _side_statistics(offset, weights, epoch_index)
    assert variance_offset > np.var(offset, ddof=1) / 100
