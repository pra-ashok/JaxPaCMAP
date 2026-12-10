"""High-dimensional neighbor search and PaCMAP pair sampling."""

from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from operator import index
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from sklearn import config_context, get_config
from sklearn.neighbors import NearestNeighbors


_EXACT_SEARCH_LIMIT = 20_000
_BACKENDS = ("auto", "sklearn", "jax", "pynndescent")
_DISTANCES = ("euclidean", "manhattan", "cosine", "angular")


@dataclass(frozen=True)
class PairSet:
    """Fixed pairs and the neighbor indices used to construct them."""

    neighbors: np.ndarray
    mid_near: np.ndarray
    further: np.ndarray
    knn_indices: np.ndarray
    n_neighbors: int
    n_MN: int
    n_FP: int
    backend: str


def _resolve_backend(backend, distance, n_samples, device):
    if backend not in _BACKENDS:
        raise ValueError(f"neighbor backend must be one of {_BACKENDS}")
    if distance not in _DISTANCES:
        raise ValueError(f"distance must be one of {_DISTANCES}")
    if backend == "pynndescent" and find_spec("pynndescent") is None:
        raise ImportError("The pynndescent backend requires the 'pynndescent' package")
    if backend != "auto":
        return backend
    if n_samples > _EXACT_SEARCH_LIMIT and find_spec("pynndescent") is not None:
        return "pynndescent"
    if getattr(device, "platform", None) in ("gpu", "tpu"):
        return "jax"
    return "sklearn"


def _positive_integer(value, name, minimum):
    try:
        value = index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _sklearn_neighbors(X, query, k, metric):
    model = NearestNeighbors(metric=metric).fit(X)
    # Some metrics, such as cosine, use scikit-learn's pairwise distance chunks.
    with config_context(working_memory=min(64, get_config()["working_memory"])):
        distances, indices = model.kneighbors(query, n_neighbors=k)
    return indices, distances


def _unit_rows(X):
    norm = jnp.linalg.norm(X, axis=1, keepdims=True)
    return X / jnp.where(norm > 0, norm, 1)


@partial(jax.jit, static_argnames=("k", "metric", "exclude_self"))
def _jax_top_k(reference, query, start, *, k, metric, exclude_self):
    if metric == "cosine":
        dot = jnp.matmul(query, reference.T, precision=jax.lax.Precision.HIGHEST)
        distances = jnp.clip(1 - dot, 0, 2)
    else:
        delta = query[:, None] - reference[None, :]
        distances = jnp.sum(jnp.abs(delta) if metric == "manhattan" else delta**2, axis=2)
    if exclude_self:
        rows = jnp.arange(query.shape[0])
        distances = distances.at[rows, start + rows].set(jnp.inf)
    negative_distances, indices = jax.lax.top_k(-distances, k)
    distances = -negative_distances
    if metric == "euclidean":
        distances = jnp.sqrt(distances)
    return indices, distances


def _jax_neighbors(X, query, k, metric, block_size, device):
    reference = jax.device_put(X, device)
    if metric == "cosine":
        reference = _unit_rows(reference)

    exclude_self = query is None
    n_queries = len(X) if exclude_self else len(query)
    indices = np.empty((n_queries, k), dtype=np.int32)
    distances = np.empty_like(indices, dtype=np.float32)
    # Bound the main distance block to 64 MiB even when the reference is large.
    block_size = min(block_size, max(1, len(X) - 1), max(1, 16_777_216 // len(X)))
    for start in range(0, n_queries, block_size):
        stop = min(start + block_size, n_queries)
        if exclude_self:
            block = reference[start:stop]
        else:
            block = jax.device_put(query[start:stop], device)
            if metric == "cosine":
                block = _unit_rows(block)
        idx, dist = _jax_top_k(
            reference,
            block,
            start,
            k=k,
            metric=metric,
            exclude_self=exclude_self,
        )
        indices[start:stop], distances[start:stop] = jax.device_get((idx, dist))
    return indices, distances


def _strip_self(indices, distances, self_indices):
    """Keep the first k neighbors other than self out of k+1 candidates."""
    k = indices.shape[1] - 1
    is_self = indices == self_indices[:, None]
    skip = np.where(is_self.any(axis=1), is_self.argmax(axis=1), k)
    columns = np.arange(k)
    columns = columns + (columns >= skip[:, None])
    return (
        np.take_along_axis(indices, columns, axis=1),
        np.take_along_axis(distances, columns, axis=1),
    )


def _approximate_neighbors(X, query, k, metric, random_state):
    from pynndescent import NNDescent

    extra = k + (query is None)
    seed = int(np.random.default_rng(random_state).integers(0, 2**31 - 1))
    model = NNDescent(
        X,
        n_neighbors=min(len(X), max(15, extra)),
        metric=metric,
        random_state=seed,
        n_jobs=1,
    )
    if query is None:
        indices, distances = model.neighbor_graph
        indices, distances = _strip_self(
            indices[:, :extra],
            distances[:, :extra],
            np.arange(len(X)),
        )
    else:
        indices, distances = model.query(query, k=k)

    # Approximate search can leave incomplete rows for some input distributions.
    missing = (indices < 0).any(axis=1) | ~np.isfinite(distances).all(axis=1)
    if missing.any():
        if query is None:
            rows = np.flatnonzero(missing)
            exact_indices, exact_distances = _sklearn_neighbors(X, X[rows], k + 1, metric)
            indices[missing], distances[missing] = _strip_self(
                exact_indices,
                exact_distances,
                rows,
            )
        else:
            indices[missing], distances[missing] = _sklearn_neighbors(X, query[missing], k, metric)
    return indices, distances


def nearest_neighbors(
    X,
    k,
    *,
    query=None,
    backend="jax",
    distance="euclidean",
    block_size=1024,
    device=None,
    random_state=None,
):
    """Return sorted neighbor indices and raw distances for dense float32 data.

    When query is omitted, exclude each row's own index even among duplicates.
    An explicit query treats every fitted row as eligible. Angular distance is
    the chord distance between unit vectors, sqrt(2 * cosine_distance).
    """
    k = _positive_integer(k, "k", 0)
    block_size = _positive_integer(block_size, "block_size", 1)
    n_samples = len(X)
    n_queries = n_samples if query is None else len(query)
    limit = n_samples - (query is None)
    if k > limit:
        raise ValueError(f"k must be at most {limit} for this neighbor search")
    resolved = _resolve_backend(backend, distance, n_samples, device)
    if k == 0 or n_queries == 0:
        return np.empty((n_queries, k), dtype=np.int32), np.empty((n_queries, k), dtype=np.float32)

    if n_samples * n_queries > _EXACT_SEARCH_LIMIT**2:
        if resolved == "jax":
            warnings.warn(
                "Exact JAX neighbor search compares every query with every fitted row",
                RuntimeWarning,
                stacklevel=2,
            )
        elif backend == "auto" and resolved == "sklearn":
            warnings.warn(
                "Using exact CPU neighbor search on a large input. Install pynndescent "
                "to enable approximate search with neighbor_backend='auto'",
                RuntimeWarning,
                stacklevel=2,
            )

    metric = "cosine" if distance == "angular" else distance
    if resolved == "jax":
        indices, distances = _jax_neighbors(X, query, k, metric, block_size, device)
    elif resolved == "pynndescent":
        indices, distances = _approximate_neighbors(X, query, k, metric, random_state)
    else:
        indices, distances = _sklearn_neighbors(X, query, k, metric)
    if distance == "angular":
        distances = np.sqrt(2 * np.maximum(distances, 0))
    return indices.astype(np.int32, copy=False), distances.astype(np.float32, copy=False)


def _rerank_neighbors(indices, distances, n_neighbors):
    # Ranks are one-based in the PaCMAP paper. Use the available ranks when
    # fewer than six candidates exist, and use all if ranks four through six
    # are empty.
    local_distances = distances[:, 3:6] if distances.shape[1] > 3 else distances
    sigma = np.maximum(local_distances.mean(axis=1), 1e-10)
    neighbors = np.empty((len(indices), n_neighbors), dtype=np.int32)
    block_size = max(1, 1_048_576 // indices.shape[1])
    for start in range(0, len(indices), block_size):
        block = slice(start, start + block_size)
        scaled = (distances[block] / sigma[block, None]) * (
            distances[block] / sigma[indices[block]]
        )
        order = np.argsort(scaled, axis=1, kind="stable")[:, :n_neighbors]
        neighbors[block] = np.take_along_axis(indices[block], order, axis=1)
    return neighbors


def _candidate_ranks(rng, n_rows, available, count):
    """Draw a small ordered sample without replacement for every row."""
    ranks = np.empty((n_rows, count), dtype=np.int32)
    for column in range(count):
        draws = rng.integers(available - column, size=n_rows, dtype=np.int32)
        excluded = np.sort(ranks[:, :column], axis=1) - np.arange(column)
        ranks[:, column] = draws + (excluded <= draws[:, None]).sum(axis=1)
    return ranks


def _mid_near_indices(X, count, metric, rng):
    size, dimensions = X.shape
    mid_near = np.empty((size, count), dtype=np.int32)
    if count == 0:
        return mid_near
    norms = np.linalg.norm(X, axis=1) if metric in {"cosine", "angular"} else None
    block_size = min(1024, max(1, 1_048_576 // (6 * dimensions)))
    for start in range(0, size, block_size):
        selected = mid_near[start : start + block_size]
        anchors = np.arange(start, start + len(selected), dtype=np.int32)
        anchor_vectors = X[anchors, None]
        for column in range(count):
            available = size - 1 - column
            ranks = _candidate_ranks(rng, len(anchors), available, min(6, available))
            excluded = np.sort(np.column_stack((anchors, selected[:, :column])), axis=1)
            # If b[j] is the jth excluded index, b[j] - j is its position
            # in the compressed sample space. Shift a drawn rank past every
            # exclusion at or below that rank to recover the original index.
            gaps = excluded - np.arange(column + 1)
            candidates = ranks + (gaps[:, :, None] <= ranks[:, None, :]).sum(axis=1)
            vectors = X[candidates]
            if norms is not None:
                denom = norms[anchors, None] * norms[candidates]
                dot = np.einsum("nid,nkd->nk", anchor_vectors, vectors)
                scores = -dot / np.where(denom > 0, denom, 1)
            else:
                delta = vectors - anchor_vectors
                scores = (
                    np.abs(delta).sum(axis=2)
                    if metric == "manhattan"
                    else np.einsum(
                        "nkd,nkd->nk",
                        delta,
                        delta,
                    )
                )
            rank = min(1, candidates.shape[1] - 1)
            order = np.argsort(scores, axis=1, kind="stable")[:, rank : rank + 1]
            selected[:, column] = np.take_along_axis(candidates, order, axis=1)[:, 0]
    return mid_near


def _further_indices(neighbors, count, rng):
    size, n_neighbors = neighbors.shape
    result = np.empty((size, count), dtype=np.int32)
    if count == 0:
        return result
    available = size - 1 - n_neighbors
    positions = np.arange(n_neighbors + 1)
    for anchor, row in enumerate(neighbors):
        ranks = rng.choice(available, size=count, replace=False)
        excluded = np.sort(np.append(row, anchor)) - positions
        result[anchor] = ranks + np.searchsorted(excluded, ranks, side="right")
    return result


def _as_pairs(indices):
    pairs = np.empty((*indices.shape, 2), dtype=np.int32)
    pairs[..., 0] = np.arange(len(indices), dtype=np.int32)[:, None]
    pairs[..., 1] = indices
    return pairs.reshape(-1, 2)


def build_pairs(
    X,
    n_neighbors,
    n_MN,
    n_FP,
    *,
    random_state=None,
    neighbor_backend="jax",
    distance="euclidean",
    knn_block_size=1024,
    device=None,
):
    """Build the three fixed PaCMAP pair groups for a dense float32 matrix."""
    size = len(X)
    if size == 0:
        raise ValueError("X must contain at least one sample")
    n_neighbors = _positive_integer(n_neighbors, "n_neighbors", 0)
    n_MN = _positive_integer(n_MN, "n_MN", 0)
    n_FP = _positive_integer(n_FP, "n_FP", 0)
    _positive_integer(knn_block_size, "knn_block_size", 1)
    requested = (n_neighbors, n_MN, n_FP)
    n_neighbors = min(n_neighbors, size - 1)
    n_MN = min(n_MN, size - 1)
    n_FP = min(n_FP, size - 1 - n_neighbors)
    counts = (n_neighbors, n_MN, n_FP)
    if counts != requested:
        warnings.warn(
            f"Reduced (n_neighbors, n_MN, n_FP) from {requested} to {counts} for {size} samples",
            RuntimeWarning,
            stacklevel=2,
        )

    backend = _resolve_backend(neighbor_backend, distance, size, device)
    rng = np.random.default_rng(random_state)
    knn_seed = int(rng.integers(0, 2**31 - 1))
    if n_neighbors:
        indices, distances = nearest_neighbors(
            X,
            min(n_neighbors + 50, size - 1),
            backend=neighbor_backend,
            distance=distance,
            block_size=knn_block_size,
            device=device,
            random_state=knn_seed,
        )
        neighbors = _rerank_neighbors(indices, distances, n_neighbors)
    else:
        neighbors = np.empty((size, 0), dtype=np.int32)
    mid_near = _mid_near_indices(X, n_MN, distance, rng)
    further = _further_indices(neighbors, n_FP, rng)
    return PairSet(
        _as_pairs(neighbors),
        _as_pairs(mid_near),
        _as_pairs(further),
        neighbors,
        n_neighbors,
        n_MN,
        n_FP,
        backend,
    )
