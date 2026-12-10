"""Pairwise PaCMAP objectives and device-side Adam optimization."""

import math
from functools import partial
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.typing import ArrayLike


class OptimizationResult(NamedTuple):
    embedding: jax.Array
    loss_history: jax.Array
    snapshots: jax.Array


def phase_weights(step: ArrayLike, num_iters: tuple[int, int, int] = (100, 100, 250)) -> jax.Array:
    """Return the neighbor, mid-near, and further-pair weights for an update."""
    first, second, _ = num_iters
    in_first = step < first
    in_second = step < first + second
    fraction = jnp.asarray(step, dtype=jnp.float32) / jnp.maximum(first, 1)
    mid_near_ramp = (1.0 - fraction) * 1000.0 + fraction * 3.0
    neighbor = jnp.where(in_first, 2.0, jnp.where(in_second, 3.0, 1.0))
    mid_near = jnp.where(in_first, mid_near_ramp, jnp.where(in_second, 3.0, 0.0))
    return jnp.stack((neighbor, mid_near, jnp.ones_like(neighbor)))


def _pair_terms(y, reference, pairs, scale, weight, *, repel=False):
    difference = y[pairs[:, 0]] - reference[pairs[:, 1]]
    distance = 1.0 + jnp.sum(jnp.square(difference), axis=1)
    denominator = scale + distance
    if repel:
        loss = weight / denominator
        slope = -2.0 * weight
    else:
        loss = weight * (distance / denominator)
        slope = 2.0 * scale * weight
    contribution = (slope / jnp.square(denominator))[:, None] * difference
    return jnp.sum(loss), contribution


@jax.jit
def pacmap_loss(
    y: ArrayLike,
    pair_neighbors: ArrayLike,
    pair_MN: ArrayLike,
    pair_FP: ArrayLike,
    weights: ArrayLike | tuple[float, float, float],
) -> jax.Array:
    """Sum the weighted losses for all directed pairs in each pair set."""
    neighbor, mid_near, further = jnp.asarray(weights, dtype=y.dtype)
    nn_loss, _ = _pair_terms(y, y, pair_neighbors, 10.0, neighbor)
    mn_loss, _ = _pair_terms(y, y, pair_MN, 10000.0, mid_near)
    fp_loss, _ = _pair_terms(y, y, pair_FP, 1.0, further, repel=True)
    return nn_loss + mn_loss + fp_loss


def _add_pair_gradient(gradient, pairs, contribution):
    gradient = gradient.at[pairs[:, 0]].add(contribution)
    return gradient.at[pairs[:, 1]].add(-contribution)


def _adam_update(y, first_moment, second_moment, gradient, step, learning_rate):
    beta1, beta2 = 0.9, 0.999
    first_moment += (1.0 - beta1) * (gradient - first_moment)
    second_moment += (1.0 - beta2) * (jnp.square(gradient) - second_moment)
    # expm1 preserves precision when the moment decay is close to one.
    update = jnp.asarray(step + 1, dtype=y.dtype)
    correction1 = -jnp.expm1(update * math.log(beta1))
    correction2 = -jnp.expm1(update * math.log(beta2))
    corrected_rate = learning_rate * jnp.sqrt(correction2) / correction1
    y = y - corrected_rate * first_moment / (jnp.sqrt(second_moment) + 1e-7)
    return y, first_moment, second_moment


def _run_optimization(y0, loss_and_gradient, num_iters, learning_rate, snapshot_steps):
    total = sum(num_iters)
    learning_rate = jnp.asarray(learning_rate, dtype=y0.dtype)
    snapshots = jnp.zeros((len(snapshot_steps), *y0.shape), dtype=y0.dtype)
    if snapshot_steps:
        # Map update counts to buffer rows. A negative row means no snapshot.
        snapshot_rows = jnp.full((total + 1,), -1, dtype=jnp.int32)
        snapshot_rows = snapshot_rows.at[jnp.asarray(snapshot_steps)].set(
            jnp.arange(len(snapshot_steps), dtype=jnp.int32)
        )
        if 0 in snapshot_steps:
            snapshots = snapshots.at[snapshot_steps.index(0)].set(y0)

    def step_fn(carry, step):
        y, first_moment, second_moment, snapshots = carry
        weights = phase_weights(step, num_iters).astype(y.dtype)
        loss, gradient = loss_and_gradient(y, weights)
        y, first_moment, second_moment = _adam_update(
            y, first_moment, second_moment, gradient, step, learning_rate
        )
        if snapshot_steps:
            row = snapshot_rows[step + 1]
            snapshots = lax.cond(
                row >= 0,
                lambda buffer: buffer.at[row].set(y),
                lambda buffer: buffer,
                snapshots,
            )
        return (y, first_moment, second_moment, snapshots), loss

    initial_state = (y0, jnp.zeros_like(y0), jnp.zeros_like(y0), snapshots)
    (y, _, _, snapshots), loss_history = lax.scan(
        step_fn, initial_state, jnp.arange(total, dtype=jnp.int32)
    )
    return OptimizationResult(y, loss_history, snapshots)


@partial(jax.jit, static_argnames=("num_iters", "snapshot_steps"))
def optimize_embedding(
    y0: ArrayLike,
    pair_neighbors: ArrayLike,
    pair_MN: ArrayLike,
    pair_FP: ArrayLike,
    *,
    num_iters: tuple[int, int, int] = (100, 100, 250),
    learning_rate: float = 1.0,
    snapshot_steps: tuple[int, ...] = (),
) -> OptimizationResult:
    """Optimize the embedding, recording each objective before its update.

    Snapshot steps are distinct counts of completed updates. Step zero records
    the initialization, and snapshots follow the order of the requested steps.
    """

    def loss_and_gradient(y, weights):
        neighbor, mid_near, further = weights
        nn_loss, nn_gradient = _pair_terms(y, y, pair_neighbors, 10.0, neighbor)
        gradient = _add_pair_gradient(jnp.zeros_like(y), pair_neighbors, nn_gradient)

        def add_mid_near(gradient):
            loss, contribution = _pair_terms(y, y, pair_MN, 10000.0, mid_near)
            return loss, _add_pair_gradient(gradient, pair_MN, contribution)

        mn_loss, gradient = lax.cond(
            mid_near != 0,
            add_mid_near,
            lambda gradient: (jnp.zeros((), dtype=y.dtype), gradient),
            gradient,
        )
        fp_loss, fp_gradient = _pair_terms(y, y, pair_FP, 1.0, further, repel=True)
        gradient = _add_pair_gradient(gradient, pair_FP, fp_gradient)
        return nn_loss + mn_loss + fp_loss, gradient

    return _run_optimization(y0, loss_and_gradient, num_iters, learning_rate, snapshot_steps)


@partial(jax.jit, static_argnames=("num_iters",))
def optimize_transform(
    y0: ArrayLike,
    reference: ArrayLike,
    pair_neighbors: ArrayLike,
    *,
    num_iters: int | tuple[int, int, int] = 100,
    learning_rate: float = 1.0,
) -> OptimizationResult:
    """Optimize new points using neighbor attractions to fixed reference points.

    Pair columns index the new and reference points, respectively. An integer
    iteration count uses unit neighbor weight, while a tuple uses PaCMAP's
    three-phase neighbor weights.
    """
    if isinstance(num_iters, Integral):
        num_iters = (0, 0, num_iters)

    def loss_and_gradient(y, weights):
        loss, contribution = _pair_terms(y, reference, pair_neighbors, 10.0, weights[0])
        gradient = jnp.zeros_like(y).at[pair_neighbors[:, 0]].add(contribution)
        return loss, gradient

    return _run_optimization(y0, loss_and_gradient, num_iters, learning_rate, ())
