import numpy as np

from diagnostics.stage2_basis_stability import (
    normalized_physical_covariance_difference,
    value_hash,
)


def test_value_hash_is_array_content_and_shape_sensitive():
    first = np.eye(2, dtype=complex)
    assert value_hash(first) == value_hash(first.copy())
    assert value_hash(first) != value_hash(2.0 * first)
    assert value_hash(first) != value_hash(first.reshape(1, 4))


def test_normalized_physical_covariance_difference_is_zero_for_same_output():
    analog = np.array(
        [[[1.0, 0.0], [0.0, 1.0], [1.0j, 0.0]]],
        dtype=complex,
    )
    communication = np.zeros((1, 1, 2, 2), dtype=complex)
    communication[0, 0] = np.diag([0.4, 0.2])
    sensing = np.array([np.diag([0.1, 0.3])], dtype=complex)
    difference = normalized_physical_covariance_difference(
        analog,
        communication,
        sensing,
        analog,
        communication,
        sensing,
    )
    assert difference <= 1.0e-12


def test_normalized_physical_covariance_difference_detects_change():
    analog = np.eye(2, dtype=complex)[None, :, :]
    communication = np.zeros((1, 1, 2, 2), dtype=complex)
    communication[0, 0] = np.diag([0.4, 0.2])
    sensing = np.array([np.diag([0.1, 0.3])], dtype=complex)
    changed = communication.copy()
    changed[0, 0, 0, 0] += 0.1
    difference = normalized_physical_covariance_difference(
        analog,
        communication,
        sensing,
        analog,
        changed,
        sensing,
    )
    assert difference > 0.0
