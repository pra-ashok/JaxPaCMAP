"""Validated, scikit-learn-style interface to the JAX PaCMAP optimizer.

Preprocessing and graph bookkeeping run on the host. The optimization loop
runs on a single JAX device. Exact JAX neighbour search is available separately
from the choice of optimization device.
"""

from __future__ import annotations

from numbers import Integral, Real
from time import perf_counter
import warnings

import jax
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.utils.validation import check_array, check_is_fitted

from ._optim import optimize_embedding, optimize_transform, pacmap_loss, phase_weights
from ._pairs import build_pairs, nearest_neighbors


def _positive_int(value, name, *, allow_zero=False):
    lower = 0 if allow_zero else 1
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}; got {value!r}.")
    return int(value)


def _finite_number(value, name, *, allow_zero=False):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or (value < 0 if allow_zero else value <= 0)
    ):
        relation = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {relation}; got {value!r}.")
    return float(value)


def _iteration_counts(value):
    # Match the original Python API: an integer controls only phase three.
    if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
        return (100, 100, _positive_int(value, "num_iters", allow_zero=True))
    if (
        not isinstance(value, (tuple, list, np.ndarray))
        or (isinstance(value, np.ndarray) and value.ndim != 1)
        or len(value) != 3
    ):
        raise ValueError("num_iters must be an integer or a length-three sequence of integers.")
    result = tuple(_positive_int(v, "num_iters phase", allow_zero=True) for v in value)
    if sum(result) == 0:
        raise ValueError("num_iters must specify at least one optimization step.")
    return result


def _resolve_device(value):
    if value is None:
        return jax.devices()[0]
    if isinstance(value, jax.Device):
        return value
    if not isinstance(value, str):
        raise ValueError(
            "device must be None, a jax.Device, or 'cpu', 'gpu[:index]', 'tpu[:index]'."
        )
    fields = value.lower().split(":")
    if len(fields) > 2 or fields[0] not in {"cpu", "gpu", "tpu"}:
        raise ValueError(f"Unsupported JAX device selector: {value!r}.")
    try:
        index = int(fields[1]) if len(fields) == 2 else 0
        devices = jax.devices(fields[0])
        if index < 0 or index >= len(devices):
            raise ValueError("index out of range")
        return devices[index]
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Requested JAX device {value!r} is unavailable: {exc}") from exc


def _validate_pairs(value, name, n_samples):
    array = np.asarray(jax.device_get(value))
    if array.size == 0:
        if array.shape not in {(0,), (0, 2)}:
            raise ValueError(f"{name} must have shape (n_pairs, 2).")
        return np.empty((0, 2), dtype=np.int32)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n_pairs, 2).")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must contain integer indices.")
    if np.any(array < 0) or np.any(array >= n_samples):
        raise ValueError(f"{name} contains indices outside [0, {n_samples}).")
    if np.any(array[:, 0] == array[:, 1]):
        raise ValueError(f"{name} contains self-pairs.")
    return np.array(array, dtype=np.int32, order="C", copy=True)


class PaCMAP(TransformerMixin, BaseEstimator):
    """Pairwise Controlled Manifold Approximation Projection in JAX.

    Parameters
    ----------
    n_components : int, default=2
        Embedding dimensionality. PCA initialization needs at least this many
        available principal components; custom/random initialization does not.
    n_neighbors : int or None, default=10
        Number of near pairs per point. None uses the reference size heuristic.
    MN_ratio, FP_ratio : float, default=0.5, 2.0
        Mid-near/further pair counts relative to n_neighbors. Zero is supported.
    pair_neighbors, pair_MN, pair_FP : integer arrays or None
        Optional complete fixed pair graph. Supply all three together. Empty
        mid-near/further arrays are allowed. No graph sampling is then performed.
    distance : str, default='euclidean'
        Input-space metric: euclidean, manhattan, angular, or cosine. The
        low-dimensional objective always uses squared Euclidean distances.
    lr : float, default=1.0
        Adam learning rate, using the reference epsilon placement.
    num_iters : tuple of three ints or int, default=(100, 100, 250)
        Iterations in the three optimization phases. For compatibility with
        reference PaCMAP an integer means (100, 100, num_iters), not a total.
    apply_pca : bool, default=True
        Reduce inputs with more than 100 features to at most 100 PCs. This is
        distinct from the initialization passed to fit/fit_transform.
    random_state : nonnegative int or None, default=None
        Local random seed. Does not change NumPy's global RNG state.
    neighbor_backend : {'auto', 'sklearn', 'jax', 'pynndescent'}, default='jax'
        Neighbour search implementation. 'jax' uses exact blocked distances;
        it avoids an N-by-N allocation but still has quadratic arithmetic cost.
    knn_block_size : int, default=1024
        Maximum query rows in exact JAX distance blocks. Reduce for low memory.
    device : None, str, or jax.Device, default=None
        Device for optimization, and for the JAX neighbour backend. None uses
        JAX's default device. Examples: 'cpu', 'gpu', 'gpu:1'.
    output_type : {'numpy', 'jax'}, default='numpy'
        Type returned by fit_transform/transform and stored in embedding_.
    intermediate : bool, default=False
        Store selected snapshots in intermediate_embeddings_. fit_transform
        still returns the final two-dimensional matrix.
    intermediate_snapshots : sequence of ints or None
        Completed-step counts to retain. Zero is initialization. None selects
        the reference snapshot schedule within num_iters plus the final step.
    verbose : bool, default=False
        Print phase timings after completion, without per-iteration transfers.

    Notes
    -----
    This estimator intentionally does not promise coordinate equality with
    reference PaCMAP: neighbour search, PRNG, and reduction order can differ.
    Explicit initialization arrays are used unchanged, not standardized.
    For frozen pairs the loss is differentiable in embedding coordinates;
    the complete estimator, including neighbour selection, is not end-to-end
    differentiable. GPU scatter reductions need not be bitwise deterministic.
    """

    def __init__(
        self,
        n_components=2,
        n_neighbors=10,
        MN_ratio=0.5,
        FP_ratio=2.0,
        pair_neighbors=None,
        pair_MN=None,
        pair_FP=None,
        distance="euclidean",
        lr=1.0,
        num_iters=(100, 100, 250),
        apply_pca=True,
        random_state=None,
        neighbor_backend="jax",
        knn_block_size=1024,
        device=None,
        output_type="numpy",
        intermediate=False,
        intermediate_snapshots=None,
        verbose=False,
    ):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.MN_ratio = MN_ratio
        self.FP_ratio = FP_ratio
        self.pair_neighbors = pair_neighbors
        self.pair_MN = pair_MN
        self.pair_FP = pair_FP
        self.distance = distance
        self.lr = lr
        self.num_iters = num_iters
        self.apply_pca = apply_pca
        self.random_state = random_state
        self.neighbor_backend = neighbor_backend
        self.knn_block_size = knn_block_size
        self.device = device
        self.output_type = output_type
        self.intermediate = intermediate
        self.intermediate_snapshots = intermediate_snapshots
        self.verbose = verbose

    def __sklearn_clone__(self):
        if not isinstance(self.device, jax.Device):
            return super().__sklearn_clone__()
        # A JAX device is immutable and cannot be deep-copied by scikit-learn.
        params = self.get_params(deep=False)
        for name, value in params.items():
            if name != "device":
                params[name] = clone(value, safe=False)
        return type(self)(**params)

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("device_", None)
        if isinstance(self.device, jax.Device):
            platform = self.device.platform
            position = jax.devices(platform).index(self.device)
            state["_serialized_device"] = f"{platform}:{position}"
            state.pop("device")
        return state

    def __setstate__(self, state):
        selector = state.pop("_serialized_device", None)
        if selector is not None:
            state["device"] = _resolve_device(selector)
        super().__setstate__(state)
        if hasattr(self, "embedding_jax_"):
            self.device_ = _resolve_device(self.device)
            self.embedding_jax_ = jax.device_put(self.embedding_jax_, self.device_)
            if self.output_type == "jax":
                self.embedding_ = self.embedding_jax_
                self.intermediate_embeddings_ = jax.device_put(
                    self.intermediate_embeddings_, self.device_
                )

    def _validate_options(self):
        _positive_int(self.n_components, "n_components")
        if self.n_neighbors is not None:
            _positive_int(self.n_neighbors, "n_neighbors")
        _finite_number(self.MN_ratio, "MN_ratio", allow_zero=True)
        _finite_number(self.FP_ratio, "FP_ratio", allow_zero=True)
        _finite_number(self.lr, "lr")
        _positive_int(self.knn_block_size, "knn_block_size")
        if self.random_state is not None:
            _positive_int(self.random_state, "random_state", allow_zero=True)
            if self.random_state >= 2**32:
                raise ValueError("random_state must be smaller than 2**32.")
        if self.distance not in {"euclidean", "manhattan", "angular", "cosine"}:
            raise ValueError("distance must be 'euclidean', 'manhattan', 'angular', or 'cosine'.")
        if self.neighbor_backend not in {"auto", "jax", "sklearn", "pynndescent"}:
            raise ValueError("neighbor_backend must be 'auto', 'jax', 'sklearn', or 'pynndescent'.")
        if self.output_type not in {"numpy", "jax"}:
            raise ValueError("output_type must be 'numpy' or 'jax'.")
        for name in ("apply_pca", "intermediate", "verbose"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean.")
        supplied = tuple(p is not None for p in (self.pair_neighbors, self.pair_MN, self.pair_FP))
        if any(supplied) and not all(supplied):
            raise ValueError("Supply all of pair_neighbors, pair_MN, pair_FP together, or none.")
        self.num_iters_ = _iteration_counts(self.num_iters)
        self.device_ = _resolve_device(self.device)

    def _preprocess_fit(self, X):
        self.preprocessing_pca_ = None
        if self.apply_pca and X.shape[1] > 100:
            components = min(100, X.shape[0] - 1, X.shape[1])
            self.preprocessing_pca_ = PCA(
                n_components=components, svd_solver="randomized", random_state=self._seed_
            )
            result = self.preprocessing_pca_.fit_transform(X)
            self.input_min_ = None
            self.input_scale_ = None
            self.input_mean_ = None
        else:
            self.input_min_ = float(np.min(X))
            self.input_scale_ = float(np.max(X)) - self.input_min_
            if self.input_scale_ == 0:
                self.input_scale_ = 1.0
            normalized = (X.astype(np.float64) - self.input_min_) / self.input_scale_
            self.input_mean_ = normalized.mean(axis=0)
            result = normalized - self.input_mean_
        result = np.asarray(result, dtype=np.float32, order="C")
        if not np.all(np.isfinite(result)):
            raise ValueError("Preprocessing overflowed; rescale the input before fitting.")
        return result

    def _preprocess_transform(self, X):
        if self.preprocessing_pca_ is not None:
            result = self.preprocessing_pca_.transform(X)
        else:
            result = (X.astype(np.float64) - self.input_min_) / self.input_scale_ - self.input_mean_
        result = np.asarray(result, dtype=np.float32, order="C")
        if not np.all(np.isfinite(result)):
            raise ValueError("Preprocessing overflowed; check the scale of new input data.")
        return result

    def _initialize(self, X, init, rng):
        self.initialization_pca_ = None
        if init is None:
            init = "pca"
        if isinstance(init, str):
            if init == "random":
                return (rng.standard_normal((len(X), self.n_components)) * 1e-4).astype(np.float32)
            if init != "pca":
                raise ValueError(
                    "init must be 'pca', 'random', or a finite (n_samples, n_components) array."
                )
            if self.n_components > min(X.shape):
                raise ValueError(
                    "PCA init needs n_components <= min(n_samples, processed features); use random init."
                )
            if self.preprocessing_pca_ is not None:
                result = X[:, : self.n_components] * 0.01
            elif not np.any(np.ptp(X, axis=0) > 0):
                result = np.zeros((len(X), self.n_components), dtype=np.float32)
            else:
                self.initialization_pca_ = PCA(
                    n_components=self.n_components, svd_solver="full", random_state=self._seed_
                )
                result = self.initialization_pca_.fit_transform(X) * 0.01
            if not np.any(np.ptp(result, axis=0) > 0):
                warnings.warn(
                    "PCA initialization has no variance; using random initialization.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                result = rng.standard_normal((len(X), self.n_components)) * 1e-4
            return np.array(result, dtype=np.float32, order="C", copy=True)
        result = check_array(init, dtype=np.float32, order="C", copy=True)
        if result.shape != (len(X), self.n_components):
            raise ValueError(
                f"init must have shape {(len(X), self.n_components)}; got {result.shape}."
            )
        return result

    def _snapshot_steps(self):
        if not self.intermediate:
            return ()
        total = sum(self.num_iters_)
        if self.intermediate_snapshots is None:
            candidates = (0, 10, 30, 60, 100, 120, 140, 170, 200, 250, 300, 350, 450)
            return tuple(sorted({v for v in candidates if v <= total} | {total}))
        try:
            requested = iter(self.intermediate_snapshots)
        except TypeError as exc:
            raise ValueError("intermediate_snapshots must be a sequence of integers.") from exc
        values = tuple(
            _positive_int(v, "intermediate_snapshots", allow_zero=True) for v in requested
        )
        if any(v > total for v in values) or any(a >= b for a, b in zip(values, values[1:])):
            raise ValueError(
                "intermediate_snapshots must be strictly increasing and within [0, total steps]."
            )
        return values

    def fit(self, X, y=None, init="pca"):
        """Fit an embedding of dense samples-by-features data; return self.

        y is ignored. The input and explicitly supplied initial coordinates are
        copied. Explicit initial coordinates are used without rescaling.
        """
        previous_state = self.__dict__.copy()
        try:
            self._fit(X, init)
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(previous_state)
            raise
        return self

    def _fit(self, X, init):
        start = perf_counter()
        self._validate_options()
        X = check_array(X, dtype=np.float32, order="C", copy=True, ensure_min_samples=2)
        if len(X) > np.iinfo(np.int32).max:
            raise ValueError("This version uses int32 pair indices.")
        self.n_features_in_ = X.shape[1]
        self.n_samples_fit_ = len(X)
        rng = np.random.default_rng(self.random_state)
        self._seed_ = int(rng.integers(0, 2**31 - 1))
        self.X_fit_ = self._preprocess_fit(X)
        self.timings_ = {"preprocessing": perf_counter() - start}
        if self.n_neighbors is None:
            requested = 10 if len(X) <= 10000 else int(round(10 + 15 * (np.log10(len(X)) - 4)))
        else:
            requested = int(self.n_neighbors)
        n_MN = int(round(requested * self.MN_ratio))
        n_FP = int(round(requested * self.FP_ratio))

        pairs_start = perf_counter()
        if self.pair_neighbors is None:
            pairs = build_pairs(
                self.X_fit_,
                requested,
                n_MN,
                n_FP,
                random_state=self._seed_,
                neighbor_backend=self.neighbor_backend,
                distance=self.distance,
                knn_block_size=self.knn_block_size,
                device=self.device_,
            )
            self.pair_neighbors_ = pairs.neighbors
            self.pair_MN_ = pairs.mid_near
            self.pair_FP_ = pairs.further
            self.n_neighbors_, self.n_MN_, self.n_FP_ = pairs.n_neighbors, pairs.n_MN, pairs.n_FP
            self.neighbor_backend_ = pairs.backend
        else:
            self.pair_neighbors_ = _validate_pairs(self.pair_neighbors, "pair_neighbors", len(X))
            self.pair_MN_ = _validate_pairs(self.pair_MN, "pair_MN", len(X))
            self.pair_FP_ = _validate_pairs(self.pair_FP, "pair_FP", len(X))
            if len(self.pair_neighbors_) == 0:
                raise ValueError("pair_neighbors must contain at least one pair.")
            self.n_neighbors_ = min(requested, len(X) - 1)
            self.n_MN_, self.n_FP_ = None, None  # Custom graphs may have nonuniform degrees.
            self.neighbor_backend_ = "precomputed"
        self.pair_counts_ = {
            "neighbors": len(self.pair_neighbors_),
            "mid_near": len(self.pair_MN_),
            "further": len(self.pair_FP_),
        }
        self.timings_["pairs"] = perf_counter() - pairs_start
        init_start = perf_counter()
        self.initial_embedding_ = self._initialize(self.X_fit_, init, rng)
        steps = self._snapshot_steps()
        self.intermediate_steps_ = np.asarray(steps, dtype=np.int32)
        self.timings_["initialization"] = perf_counter() - init_start

        opt_start = perf_counter()
        pair_arrays = [
            jax.device_put(p, self.device_)
            for p in (self.pair_neighbors_, self.pair_MN_, self.pair_FP_)
        ]
        result = optimize_embedding(
            jax.device_put(self.initial_embedding_, self.device_),
            *pair_arrays,
            num_iters=self.num_iters_,
            learning_rate=float(self.lr),
            snapshot_steps=steps,
        )
        result.embedding.block_until_ready()
        self.timings_["optimization"] = perf_counter() - opt_start
        self.embedding_jax_ = result.embedding
        if not np.all(np.isfinite(np.asarray(self.embedding_jax_))):
            raise FloatingPointError(
                "Optimization produced non-finite coordinates; try a smaller lr."
            )
        self.embedding_ = self._output(result.embedding)
        self.loss_history_ = np.asarray(result.loss_history)
        self.intermediate_embeddings_ = self._output(result.snapshots)
        self.n_iter_ = sum(self.num_iters_)
        self.final_loss_ = float(
            pacmap_loss(
                self.embedding_jax_, *pair_arrays, phase_weights(self.n_iter_ - 1, self.num_iters_)
            )
        )
        self.timings_["total"] = perf_counter() - start
        if self.verbose:
            print(f"JaxPaCMAP: {len(X)} points, {self.pair_counts_}, {self.device_}")
            print("Timing (s): " + ", ".join(f"{k}={v:.3f}" for k, v in self.timings_.items()))

    def fit_transform(self, X, y=None, init="pca"):
        """Fit and return final coordinates with shape (n_samples, n_components)."""
        return self.fit(X, y=y, init=init).embedding_

    def transform(self, X, init="nearest"):
        """Embed new observations while holding the fitted embedding fixed.

        New points are optimized independently using neighbor attraction to the
        frozen reference embedding. init='nearest' starts at the neighbor mean;
        init='random', init='pca', and explicit coordinates are also accepted.
        There is no repulsion between new points, no refit, and no inverse map.
        A previously fitted observation need not recover identical coordinates.
        """
        check_is_fitted(self, "embedding_")
        start = perf_counter()
        X = check_array(X, dtype=np.float32, order="C", copy=True, ensure_min_samples=1)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}.")
        processed = self._preprocess_transform(X)
        backend = self.neighbor_backend_
        if backend == "precomputed":
            backend = self.neighbor_backend
        indices, _ = nearest_neighbors(
            self.X_fit_,
            self.n_neighbors_,
            query=processed,
            backend=backend,
            distance=self.distance,
            block_size=self.knn_block_size,
            device=self.device_,
            random_state=self._seed_,
        )
        pairs = np.column_stack(
            (np.repeat(np.arange(len(X)), indices.shape[1]), indices.ravel())
        ).astype(np.int32)
        rng = np.random.default_rng(self._seed_)
        if isinstance(init, str):
            if init == "nearest":
                initial = np.asarray(self.embedding_jax_)[indices].mean(axis=1)
            elif init == "random":
                initial = (rng.standard_normal((len(X), self.n_components)) * 1e-4).astype(
                    np.float32
                )
            elif init == "pca":
                if self.preprocessing_pca_ is not None:
                    initial = 0.01 * processed[:, : self.n_components]
                elif self.initialization_pca_ is not None:
                    initial = 0.01 * self.initialization_pca_.transform(processed)
                else:
                    raise ValueError(
                        "PCA transform initialization is unavailable; use init='nearest'."
                    )
            else:
                raise ValueError("transform init must be 'nearest', 'pca', 'random', or an array.")
        else:
            initial = check_array(init, dtype=np.float32, order="C", copy=True)
        if initial.shape != (len(X), self.n_components):
            raise ValueError(f"transform init must have shape {(len(X), self.n_components)}.")
        result = optimize_transform(
            jax.device_put(np.asarray(initial, dtype=np.float32), self.device_),
            self.embedding_jax_,
            jax.device_put(pairs, self.device_),
            num_iters=self.num_iters_,
            learning_rate=float(self.lr),
        )
        result.embedding.block_until_ready()
        if not np.all(np.isfinite(np.asarray(result.embedding))):
            raise FloatingPointError("transform produced non-finite coordinates; try a smaller lr.")
        self.transform_loss_history_ = np.asarray(result.loss_history)
        self.transform_seconds_ = perf_counter() - start
        return self._output(result.embedding)

    def _output(self, value):
        return value if self.output_type == "jax" else np.asarray(value)

    def get_feature_names_out(self, input_features=None):
        """Names of the embedding axes for scikit-learn composition."""
        check_is_fitted(self, "embedding_")
        if input_features is not None and len(input_features) != self.n_features_in_:
            raise ValueError("input_features has the wrong length.")
        return np.asarray([f"pacmap{i}" for i in range(self.n_components)], dtype=object)
