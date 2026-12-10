import pickle

import jax
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from jax_pacmap import JaxPaCMAP, PaCMAP, pacmap_loss, phase_weights


def _data(n_samples=24, n_features=4):
    return np.random.default_rng(8).normal(size=(n_samples, n_features)).astype(np.float32)


def test_fit_is_reproducible_and_does_not_change_global_rng():
    x = _data()
    original_x = x.copy()
    before = np.random.get_state()
    model = JaxPaCMAP(n_neighbors=4, num_iters=(2, 2, 3), random_state=17, device="cpu")
    embedding = model.fit_transform(x, init="random")
    copied = clone(model)
    assert not hasattr(copied, "embedding_")
    assert copied.fit(x, init="random") is copied
    after = np.random.get_state()

    assert embedding.shape == (len(x), 2)
    assert embedding.dtype == np.float32
    assert np.isfinite(embedding).all()
    assert model.n_iter_ == 7
    assert model.neighbor_backend_ == "jax"
    assert model.loss_history_.shape == (7,)
    assert model.intermediate_embeddings_.shape == (0, len(x), 2)
    np.testing.assert_array_equal(model.get_feature_names_out(), ["pacmap0", "pacmap1"])
    np.testing.assert_array_equal(embedding, copied.embedding_)
    np.testing.assert_array_equal(model.pair_neighbors_, copied.pair_neighbors_)
    np.testing.assert_array_equal(model.pair_MN_, copied.pair_MN_)
    np.testing.assert_array_equal(model.pair_FP_, copied.pair_FP_)
    np.testing.assert_array_equal(x, original_x)
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_clone_accepts_an_explicit_jax_device():
    device = jax.devices("cpu")[0]
    neighbors = np.array([[0, 1]], dtype=np.int32)
    model = PaCMAP(device=device, pair_neighbors=neighbors)
    copied = clone(model)

    assert copied.device is device
    np.testing.assert_array_equal(copied.pair_neighbors, neighbors)
    assert copied.pair_neighbors is not neighbors


@pytest.mark.parametrize("output_type", ["numpy", "jax"])
def test_fitted_estimator_pickle_keeps_embedding_and_transform(output_type):
    x = _data()
    queries = x[:3] + 0.19
    device = jax.devices("cpu")[0] if output_type == "jax" else None
    model = PaCMAP(
        n_neighbors=4,
        num_iters=(1, 1, 2),
        intermediate=True,
        random_state=52,
        output_type=output_type,
        device=device,
    ).fit(x)
    expected = model.transform(queries)
    restored = pickle.loads(pickle.dumps(model))

    assert restored.device is device
    assert restored.device_ is model.device_
    assert type(restored.embedding_) is type(model.embedding_)
    np.testing.assert_array_equal(restored.embedding_, model.embedding_)
    np.testing.assert_array_equal(restored.intermediate_embeddings_, model.intermediate_embeddings_)
    np.testing.assert_array_equal(restored.transform(queries), expected)


def test_jax_transform_keeps_reference_embedding_frozen(monkeypatch):
    from jax_pacmap import _pairs

    def unexpected_cpu_search(*args, **kwargs):
        raise AssertionError("Default fit and transform must use JAX neighbour search")

    monkeypatch.setattr(_pairs, "_sklearn_neighbors", unexpected_cpu_search)
    x = _data()
    queries = _data(3) + 0.19
    model = PaCMAP(
        n_neighbors=4,
        num_iters=(2, 2, 4),
        random_state=30,
        output_type="jax",
        device="cpu",
    )
    fitted = model.fit_transform(x)
    assert model.neighbor_backend_ == "jax"
    before = np.array(fitted)
    result = model.transform(queries)
    separately = np.concatenate([model.transform(query[None, :]) for query in queries])

    assert isinstance(fitted, jax.Array)
    assert isinstance(result, jax.Array)
    assert result.devices() == fitted.devices()
    assert result.shape == (len(queries), 2)
    assert model.transform_loss_history_.shape == (8,)
    np.testing.assert_array_equal(model.embedding_, before)
    np.testing.assert_allclose(result, separately, rtol=1e-5, atol=2e-6)
    with pytest.raises(ValueError, match="Expected 4 features"):
        model.transform(queries[:, :3])


def test_refit_with_two_identical_samples_handles_degenerate_pca():
    model = PaCMAP(n_neighbors=4, num_iters=(1, 1, 2), random_state=12)
    model.fit(_data())
    constant = np.ones((2, 3), dtype=np.float32)
    with pytest.warns(RuntimeWarning) as warnings:
        embedding = model.fit_transform(constant)

    messages = [str(warning.message) for warning in warnings]
    assert any("Reduced" in message for message in messages)
    assert any("PCA initialization has no variance" in message for message in messages)
    assert model.n_features_in_ == 3
    assert model.n_samples_fit_ == 2
    assert model.n_neighbors_ == 1
    assert model.n_FP_ == 0
    assert model.initialization_pca_ is None
    np.testing.assert_array_equal(model.pair_neighbors_, [[0, 1], [1, 0]])
    assert embedding.shape == (2, 2)
    assert np.isfinite(embedding).all()
    assert np.isfinite(model.transform(constant)).all()


def test_high_dimensional_preprocessing_is_reused_for_transform():
    x = _data(20, 105)
    model = PaCMAP(n_neighbors=3, num_iters=(1, 1, 2), random_state=9, apply_pca=True)
    model.fit(x[:16])
    fitted_preprocessor = model.preprocessing_pca_
    result = model.transform(x[16:], init="pca")

    assert model.preprocessing_pca_ is fitted_preprocessor
    assert model.X_fit_.shape == (16, 15)
    assert model.n_features_in_ == 105
    assert result.shape == (4, 2)
    assert np.isfinite(result).all()


def test_custom_pairs_and_initialization_with_selected_snapshots():
    x = _data(8)
    rows = np.arange(len(x), dtype=np.int32)
    neighbors = np.column_stack((rows, (rows + 1) % len(rows)))
    mid_near = np.column_stack((rows, (rows + 2) % len(rows)))
    further = np.empty((0, 2), dtype=np.int32)
    init = x[:, :2].copy()
    original_init = init.copy()
    counts = (1, 2, 2)
    model = PaCMAP(
        n_neighbors=1,
        pair_neighbors=neighbors,
        pair_MN=mid_near,
        pair_FP=further,
        num_iters=counts,
        intermediate=True,
        intermediate_snapshots=(0, 2, 5),
    )
    embedding = model.fit_transform(x, init=init)

    assert model.neighbor_backend_ == "precomputed"
    assert model.pair_counts_ == {"neighbors": 8, "mid_near": 8, "further": 0}
    assert not np.shares_memory(model.pair_neighbors_, neighbors)
    np.testing.assert_array_equal(model.pair_neighbors_, neighbors)
    np.testing.assert_array_equal(model.pair_MN_, mid_near)
    np.testing.assert_array_equal(model.intermediate_steps_, [0, 2, 5])
    np.testing.assert_array_equal(model.intermediate_embeddings_[0], original_init)
    np.testing.assert_array_equal(model.intermediate_embeddings_[-1], embedding)
    np.testing.assert_array_equal(init, original_init)
    expected_loss = pacmap_loss(embedding, neighbors, mid_near, further, phase_weights(4, counts))
    assert model.final_loss_ == pytest.approx(float(expected_loss))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"num_iters": (0, 0, 0)}, "at least one optimization step"),
        ({"num_iters": np.array(12)}, "num_iters must be an integer"),
        ({"n_components": True}, "n_components must be an integer"),
        ({"pair_neighbors": [[0, 1]]}, "Supply all"),
        ({"pair_neighbors": [[0, 0]], "pair_MN": [], "pair_FP": []}, "self-pairs"),
        ({"pair_neighbors": [[0, 24]], "pair_MN": [], "pair_FP": []}, "outside"),
        ({"intermediate": True, "intermediate_snapshots": (1, 0)}, "strictly increasing"),
        ({"intermediate": True, "intermediate_snapshots": 2}, "sequence of integers"),
        ({"device": "cpu:-1"}, "unavailable"),
    ],
)
def test_invalid_options_raise_clear_errors(options, message):
    model = PaCMAP(**{"n_neighbors": 4, "num_iters": (1, 1, 1), **options})
    with pytest.raises(ValueError, match=message):
        model.fit(_data())


def test_unfitted_and_malformed_data_errors():
    model = PaCMAP(n_neighbors=4, num_iters=(1, 1, 1))
    with pytest.raises(NotFittedError):
        model.transform(_data(3))
    with pytest.raises(ValueError, match="NaN"):
        invalid = _data()
        invalid[0, 0] = np.nan
        model.fit(invalid)
    with pytest.raises(ValueError, match="init must have shape"):
        model.fit(_data(), init=np.zeros((24, 3)))


def test_failed_refit_preserves_the_previous_embedding_and_transform():
    x = _data()
    model = PaCMAP(n_neighbors=4, num_iters=(1, 1, 2), random_state=6).fit(x)
    queries = x[:3] + 0.19
    fitted_inputs, embedding = model.X_fit_, model.embedding_
    expected = model.transform(queries)

    with pytest.raises(ValueError, match="init must have shape"):
        model.fit(_data(16, 3), init=np.zeros((16, 3)))

    assert model.n_samples_fit_ == 24
    assert model.n_features_in_ == 4
    assert model.X_fit_ is fitted_inputs
    assert model.embedding_ is embedding
    np.testing.assert_array_equal(model.transform(queries), expected)


def test_failed_first_fit_leaves_the_estimator_unfitted():
    model = PaCMAP(n_neighbors=4, num_iters=(1, 1, 2), random_state=6)
    with pytest.raises(ValueError, match="init must have shape"):
        model.fit(_data(), init=np.zeros((24, 3)))

    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    with pytest.raises(NotFittedError):
        model.transform(_data(3))
