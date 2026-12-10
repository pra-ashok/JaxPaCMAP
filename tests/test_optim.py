import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_pacmap._optim import (
    optimize_embedding,
    optimize_transform,
    pacmap_loss,
    phase_weights,
)


def _reference_pair_terms(y, reference, pair_sets, weights, move_both):
    loss = 0.0
    gradient = np.zeros_like(y)
    for kind, (pairs, weight) in enumerate(zip(pair_sets, weights, strict=True)):
        for source, target in pairs:
            offset = y[source] - reference[target]
            delta = 1.0 + np.dot(offset, offset)
            if kind == 2:
                loss += weight / (1.0 + delta)
                slope = -2.0 * weight / (1.0 + delta) ** 2
            else:
                scale = (10.0, 10000.0)[kind]
                loss += weight * delta / (scale + delta)
                slope = 2.0 * weight * scale / (scale + delta) ** 2
            gradient[source] += slope * offset
            if move_both:
                gradient[target] -= slope * offset
    return loss, gradient


def _reference_weights(step, num_iters):
    first, second, _ = num_iters
    if step < first:
        return (2.0, 1000.0 - 997.0 * step / first, 1.0)
    if step < first + second:
        return (3.0, 3.0, 1.0)
    return (1.0, 0.0, 1.0)


def _reference_adam(start, objective, total, rate):
    y = start.astype(np.float64)
    first_moment = np.zeros_like(y)
    second_moment = np.zeros_like(y)
    history = []
    states = [y.copy()]
    for step in range(total):
        loss, gradient = objective(y, step)
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient**2
        corrected_rate = rate * np.sqrt(1.0 - 0.999 ** (step + 1)) / (1.0 - 0.9 ** (step + 1))
        y -= corrected_rate * first_moment / (np.sqrt(second_moment) + 1e-7)
        history.append(loss)
        states.append(y.copy())
    return np.asarray(states), np.asarray(history)


def _fit_example():
    return (
        np.array([[-0.3, 0.4], [0.5, 0.9], [1.3, -0.1], [0.4, -0.8]], dtype=np.float32),
        np.array([[0, 1], [1, 0], [2, 3], [2, 3], [3, 0]], dtype=np.int32),
        np.array([[0, 2], [1, 3]], dtype=np.int32),
        np.array([[0, 3], [3, 1], [2, 0]], dtype=np.int32),
    )


def test_pairwise_loss_and_gradient_match_scalar_reference():
    y, *pairs = _fit_example()
    weights = (2.0, 507.0, 1.0)
    expected_loss, expected_gradient = _reference_pair_terms(
        y.astype(np.float64), y.astype(np.float64), pairs, weights, move_both=True
    )
    loss, gradient = jax.value_and_grad(pacmap_loss)(y, *pairs, weights)

    assert loss.shape == ()
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-6)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=2e-6, atol=2e-7)


def test_phase_weights_at_boundaries_and_when_phases_are_skipped():
    counts = (4, 3, 3)
    weights = jax.jit(jax.vmap(lambda step: phase_weights(step, counts)))(jnp.arange(10))
    np.testing.assert_allclose(weights, [_reference_weights(step, counts) for step in range(10)])
    np.testing.assert_array_equal(phase_weights(0, (0, 3, 2)), [3.0, 3.0, 1.0])
    np.testing.assert_array_equal(phase_weights(0, (0, 0, 2)), [1.0, 0.0, 1.0])
    np.testing.assert_array_equal(phase_weights(4, (4, 0, 2)), [1.0, 0.0, 1.0])


def test_jitted_embedding_matches_reference_adam_and_snapshots():
    y, *pairs = _fit_example()
    counts = (4, 3, 3)
    snapshots = (0, 1, 4, 7, 10)
    rate = 0.7

    def objective(embedding, step):
        return _reference_pair_terms(
            embedding, embedding, pairs, _reference_weights(step, counts), move_both=True
        )

    states, losses = _reference_adam(y, objective, sum(counts), rate)
    compiled = optimize_embedding.lower(
        y, *pairs, num_iters=counts, learning_rate=rate, snapshot_steps=snapshots
    ).compile()
    result = compiled(y, *pairs, learning_rate=rate)

    np.testing.assert_allclose(result.loss_history, losses, rtol=3e-6, atol=2e-7)
    np.testing.assert_allclose(result.embedding, states[-1], rtol=5e-6, atol=1e-6)
    np.testing.assert_allclose(result.snapshots, states[list(snapshots)], rtol=5e-6, atol=1e-6)
    np.testing.assert_array_equal(result.snapshots[0], y)
    np.testing.assert_array_equal(result.snapshots[-1], result.embedding)


def test_empty_optional_pairs_and_default_snapshot_buffer():
    y, neighbors, _, _ = _fit_example()
    no_pairs = np.empty((0, 2), dtype=np.int32)
    result = optimize_embedding(
        y, neighbors, no_pairs, no_pairs, num_iters=(0, 0, 3), learning_rate=0.1
    )

    assert result.snapshots.shape == (0, *y.shape)
    assert result.loss_history.shape == (3,)
    assert np.isfinite(result.embedding).all()
    assert result.loss_history[-1] < result.loss_history[0]


def test_transform_matches_fixed_anchor_reference():
    y = np.array([[0.6, 0.9], [3.0, 1.0]], dtype=np.float32)
    anchors = np.array([[-0.1, 0.8], [4.0, 1.7], [2.5, 3.0]], dtype=np.float32)
    original_anchors = anchors.copy()
    pairs = np.array([[0, 0], [0, 2], [1, 1]], dtype=np.int32)
    counts = (2, 3, 4)
    rate = 0.25

    def objective(embedding, step):
        neighbor, _, _ = _reference_weights(step, counts)
        return _reference_pair_terms(embedding, anchors, [pairs], (neighbor,), move_both=False)

    states, losses = _reference_adam(y, objective, sum(counts), rate)
    result = optimize_transform(y, anchors, pairs, num_iters=counts, learning_rate=rate)

    np.testing.assert_allclose(result.embedding, states[-1], rtol=5e-6, atol=1e-6)
    np.testing.assert_allclose(result.loss_history, losses, rtol=3e-6, atol=2e-7)
    np.testing.assert_array_equal(anchors, original_anchors)
    assert result.snapshots.shape == (0, *y.shape)

    fixed_weight = optimize_transform(y, anchors, pairs, num_iters=3, learning_rate=rate)
    explicit_counts = optimize_transform(y, anchors, pairs, num_iters=(0, 0, 3), learning_rate=rate)
    np.testing.assert_array_equal(fixed_weight.embedding, explicit_counts.embedding)
    np.testing.assert_array_equal(fixed_weight.loss_history, explicit_counts.loss_history)


@pytest.mark.reference
def test_full_three_phase_schedule_matches_upstream_for_fixed_pairs():
    upstream = pytest.importorskip("pacmap.pacmap")
    numba = pytest.importorskip("numba")
    size = 32
    rows = np.arange(size, dtype=np.int32)
    shifts = ((1, 2, -1), (7, 11), (15, 20, 23))
    pairs = tuple(
        np.column_stack(
            (np.repeat(rows, len(group)), ((rows[:, None] + group) % size).ravel())
        ).astype(np.int32)
        for group in shifts
    )
    initial = np.random.default_rng(14).normal(0, 0.01, (size, 3)).astype(np.float32)
    counts = (100, 100, 250)
    snapshots = (1, 10, 100, 200, 450)
    result = optimize_embedding(initial, *pairs, num_iters=counts, snapshot_steps=snapshots)
    y = initial.copy()
    first, second = np.zeros_like(y), np.zeros_like(y)
    reference_snapshots = []
    reference_losses = []
    previous_threads = numba.get_num_threads()
    numba.set_num_threads(min(2, previous_threads))
    try:
        for step in range(sum(counts)):
            w_mn, w_nn, w_fp = upstream.find_weight(1000.0, step, num_iters=counts)
            gradient = upstream.pacmap_grad(y, *pairs, w_nn, w_mn, w_fp)
            reference_losses.append(gradient[-1, 0])
            upstream.update_embedding_adam(y, gradient, first, second, 0.9, 0.999, 1.0, step)
            if step + 1 in snapshots:
                reference_snapshots.append(y.copy())
    finally:
        numba.set_num_threads(previous_threads)

    np.testing.assert_allclose(result.snapshots, reference_snapshots, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(result.loss_history, reference_losses, rtol=2e-5, atol=5e-4)
