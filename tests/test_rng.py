"""Tests for RNGManager: the reproducibility every Monte Carlo result rests on."""

import numpy as np
import pytest

from spacetimecorr import RNGManager


def _draws(manager, name, n=5):
    # Raw 64-bit outputs: numpy keeps this bit stream stable across versions.
    return manager.get(name).bit_generator.random_raw(n)


def test_same_seed_and_name_give_the_same_draws():
    assert np.array_equal(_draws(RNGManager(7), "events"), _draws(RNGManager(7), "events"))


def test_different_names_give_different_draws():
    manager = RNGManager(7)
    assert not np.array_equal(_draws(manager, "events"), _draws(manager, "flare"))


def test_different_seeds_give_different_draws():
    assert not np.array_equal(_draws(RNGManager(7), "events"), _draws(RNGManager(8), "events"))


def test_order_of_requests_does_not_matter():
    first, second = RNGManager(7), RNGManager(7)
    first.get("events")
    a = _draws(first, "flare")
    b = _draws(second, "flare")
    assert np.array_equal(a, b)


def test_get_returns_the_same_instance():
    manager = RNGManager(7)
    assert manager.get("events") is manager.get("events")
    assert manager.names() == ("events",)


@pytest.mark.parametrize("bad_seed", [1.5, "42", True, None])
def test_invalid_seed_raises(bad_seed):
    with pytest.raises(TypeError):
        RNGManager(bad_seed)


def test_stream_is_pinned():
    # Any change to how a name becomes a stream changes every Monte Carlo
    # result. If this test fails, that change "changes results".
    assert _draws(RNGManager(42), "events", 3).tolist() == [
        9905339542516326112, 11164712439543227426, 401271849974431463,
    ]
