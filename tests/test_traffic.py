import dataclasses

import numpy as np

from core.config import load_config
from core.traffic import apply_queue_update, sample_poisson_arrivals
from core.types import SystemConfig


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def test_poisson_arrivals_are_reproducible_under_seed():
    config = make_config(traffic_arrival_lambda=[1000.0, 2000.0], packet_size_bits=10.0)
    first_rng = np.random.default_rng(123)
    second_rng = np.random.default_rng(123)

    first = sample_poisson_arrivals(
        config.traffic_arrival_lambda,
        interval_seconds=0.5,
        packet_size_bits=config.packet_size_bits,
        rng=first_rng,
    )
    second = sample_poisson_arrivals(
        config.traffic_arrival_lambda,
        interval_seconds=0.5,
        packet_size_bits=config.packet_size_bits,
        rng=second_rng,
    )

    np.testing.assert_array_equal(first, second)
    assert np.all(first >= 0.0)


def test_queue_update_serves_and_caps_backlog():
    config = make_config(queue_max_bits=100.0)

    update = apply_queue_update(
        queue_bits=np.array([80.0, 10.0]),
        arrivals_bits=np.array([50.0, 5.0]),
        service_capacity_bits=np.array([20.0, 30.0]),
        config=config,
    )

    np.testing.assert_allclose(update["served_bits"], [20.0, 15.0])
    np.testing.assert_allclose(update["queue_bits"], [100.0, 0.0])
    np.testing.assert_allclose(update["dropped_bits"], [10.0, 0.0])
