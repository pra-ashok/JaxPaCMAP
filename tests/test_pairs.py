import numpy as np
import pytest

from jax_pacmap import _pairs
from jax_pacmap._pairs import build_pairs, nearest_neighbors


def test_pair_groups_are_seeded_unique_and_respect_exclusions():
    X = np.random.default_rng(24).normal(size=(75, 8)).astype(np.float32)
    legacy_state = np.random.get_state()
    first = build_pairs(X, 8, 4, 16, random_state=np.random.default_rng(42))
    assert first.backend == "jax"
    repeat = build_pairs(X, 8, 4, 16, random_state=42)
    other = build_pairs(X, 8, 4, 16, random_state=43)

    for actual, expected, count in (
        (first.neighbors, repeat.neighbors, 8),
        (first.mid_near, repeat.mid_near, 4),
        (first.further, repeat.further, 16),
    ):
        assert actual.dtype == np.int32
        assert actual.shape == (len(X) * count, 2)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[:, 0], np.repeat(np.arange(len(X)), count))
        assert np.all(actual[:, 0] != actual[:, 1])
        assert np.all(np.diff(np.sort(actual[:, 1].reshape(-1, count), axis=1)) != 0)

    for near, far in zip(first.knn_indices, first.further[:, 1].reshape(len(X), -1)):
        assert set(near).isdisjoint(far)
    assert not np.array_equal(first.mid_near, other.mid_near)
    assert not np.array_equal(first.further, other.further)

    current_legacy_state = np.random.get_state()
    np.testing.assert_array_equal(current_legacy_state[1], legacy_state[1])
    assert current_legacy_state[2:] == legacy_state[2:]


def test_default_search_uses_jax_without_cpu_neighbor_fallback(monkeypatch):
    def unexpected_cpu_search(*args, **kwargs):
        raise AssertionError("Default neighbour search must use JAX")

    monkeypatch.setattr(_pairs, "_sklearn_neighbors", unexpected_cpu_search)
    X = np.array([[0], [1], [4], [10]], dtype=np.float32)
    indices, distances = nearest_neighbors(X, 1, block_size=2)
    np.testing.assert_array_equal(indices[:, 0], [1, 0, 1, 2])
    np.testing.assert_array_equal(distances[:, 0], [1, 1, 3, 6])

    indices, distances = nearest_neighbors(
        X, 1, query=np.array([[2], [9]], dtype=np.float32), block_size=1
    )
    np.testing.assert_array_equal(indices[:, 0], [1, 3])
    np.testing.assert_array_equal(distances[:, 0], [1, 1])


def test_neighbors_are_reranked_using_fourth_through_sixth_distances():
    X = np.array([0, 0.01, 0.02, 0.03, 0.1, 0.2, 1, 2, 3, 5], dtype=np.float32)[:, None]
    pairs = build_pairs(X, 3, 0, 0, random_state=0)

    distances = np.abs(X - X.T)
    np.fill_diagonal(distances, np.inf)
    raw_neighbors = np.argsort(distances, axis=1, kind="stable")
    sigma = np.take_along_axis(distances, raw_neighbors[:, 3:6], axis=1).mean(axis=1)
    scaled = distances**2 / (sigma[:, None] * sigma)
    expected = np.argsort(scaled, axis=1, kind="stable")[:, :3]
    assert not np.array_equal(expected, raw_neighbors[:, :3])
    np.testing.assert_array_equal(pairs.knn_indices, expected)


def test_mid_near_uses_the_second_closest_remaining_candidate():
    X = np.array([0, 1, 4, 9, 16, 25], dtype=np.float32)[:, None]
    pairs = build_pairs(X, 1, 5, 0, random_state=7)

    for anchor, actual in enumerate(pairs.mid_near[:, 1].reshape(len(X), -1)):
        remaining = list(np.argsort(np.abs(X[:, 0] - X[anchor, 0]))[1:])
        for selected in actual:
            assert selected == remaining.pop(min(1, len(remaining) - 1))


@pytest.mark.parametrize("distance", ["euclidean", "manhattan", "cosine", "angular"])
def test_jax_search_matches_sklearn_for_training_rows_and_new_queries(distance):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(27, 5)).astype(np.float32)
    queries = rng.normal(size=(11, 5)).astype(np.float32)
    for query in (None, queries):
        expected_indices, expected_distances = nearest_neighbors(
            X,
            5,
            query=query,
            backend="sklearn",
            distance=distance,
        )
        indices, distances = nearest_neighbors(
            X,
            5,
            query=query,
            backend="jax",
            distance=distance,
            block_size=7,
        )
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_allclose(distances, expected_distances, rtol=2e-5, atol=2e-6)


def test_jax_euclidean_search_is_accurate_for_close_rows_beside_an_outlier():
    X = np.array([1e7, 4, 1, 2], dtype=np.float32)[:, None]
    indices, distances = nearest_neighbors(X, 1, backend="jax")
    np.testing.assert_array_equal(indices[1:, 0], [3, 3, 2])
    np.testing.assert_array_equal(distances[1:, 0], [2, 1, 1])


@pytest.mark.parametrize("backend", ["sklearn", "jax"])
def test_neighbors_exclude_self_even_when_every_vector_is_identical(backend):
    X = np.ones((9, 3), dtype=np.float32)
    indices, distances = nearest_neighbors(X, 5, backend=backend)
    assert np.all(indices != np.arange(len(X))[:, None])
    np.testing.assert_array_equal(distances, np.zeros((len(X), 5)))

    query_indices, query_distances = nearest_neighbors(X, len(X), query=X[:1], backend=backend)
    np.testing.assert_array_equal(np.sort(query_indices[0]), np.arange(len(X)))
    np.testing.assert_array_equal(query_distances, np.zeros((1, len(X))))


def test_small_data_caps_each_pair_group_to_available_candidates():
    X = np.arange(4, dtype=np.float32)[:, None]
    with pytest.warns(RuntimeWarning, match="Reduced"):
        pairs = build_pairs(X, 2, 5, 10, random_state=0)

    assert (pairs.n_neighbors, pairs.n_MN, pairs.n_FP) == (2, 3, 1)
    for anchor in range(len(X)):
        expected = set(range(len(X))) - {anchor}
        assert set(pairs.mid_near[pairs.mid_near[:, 0] == anchor, 1]) == expected
        assert set(pairs.knn_indices[anchor]) | {pairs.further[anchor, 1]} == expected


def test_largest_neighborhood_keeps_empty_further_pairs():
    X = np.arange(5, dtype=np.float32)[:, None]
    with pytest.warns(RuntimeWarning, match="Reduced"):
        pairs = build_pairs(X, 25, 0, 4, random_state=0)

    assert (pairs.n_neighbors, pairs.n_MN, pairs.n_FP) == (4, 0, 0)
    assert pairs.mid_near.shape == pairs.further.shape == (0, 2)
    assert pairs.neighbors.shape == (20, 2)
