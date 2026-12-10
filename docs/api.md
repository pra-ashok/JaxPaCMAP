# Python reference

`PaCMAP` is the main estimator. `JaxPaCMAP` is an alias for the same class.
Both names are imported from `jax_pacmap`.

```python
from jax_pacmap import PaCMAP

model = PaCMAP(
    n_components=2,
    n_neighbors=10,
    MN_ratio=0.5,
    FP_ratio=2.0,
    distance="euclidean",
    lr=1.0,
    num_iters=(100, 100, 250),
    apply_pca=True,
    random_state=42,
    neighbor_backend="jax",
    knn_block_size=1024,
    device=None,
    output_type="numpy",
)
```

The [data guide](usage.md) explains the fit settings. The
[device guide](performance.md) covers neighbour backends, device selection and
memory.

## Methods

| Method | Input and result |
| --- | --- |
| `fit(X, y=None, init="pca")` | Fit a dense, finite array with at least two rows; return the estimator. `y` is ignored. |
| `fit_transform(X, y=None, init="pca")` | Fit and return coordinates shaped `(len(X), n_components)`. |
| `transform(X, init="nearest")` | Place new rows with the same feature count in the fixed fitted map. |
| `get_params(deep=True)` | Return estimator settings using the scikit-learn interface. |
| `set_params(**params)` | Update estimator settings; refit to apply them to a map. |
| `get_feature_names_out(input_features=None)` | Return coordinate names, such as `pacmap0` and `pacmap1`. |

For fitting, `init` accepts `"pca"`, `"random"` or a finite array shaped `(len(X), n_components)`. An explicit array is copied and used without standardisation. PCA initialisation requires enough available components; use random or explicit coordinates otherwise. Constant data falls back to a small random start when PCA has zero variance, but has no structure to reveal.

For `transform`, the default `"nearest"` starts each new point at its training neighbours' mean coordinates. Random, PCA and explicit starts are also accepted. See [adding observations](usage.md#add-new-observations) for the limits of this placement procedure.

## Attributes after fitting

| Attribute | Meaning |
| --- | --- |
| `embedding_` | Final coordinates as the selected output type |
| `embedding_jax_` | Final coordinates as a JAX array |
| `initial_embedding_` | Starting coordinates |
| `pair_neighbors_`, `pair_MN_`, `pair_FP_` | Directed index pairs for the three groups |
| `pair_counts_` | Number of pairs in each group |
| `loss_history_` | Loss before each update, under that update's weights |
| `final_loss_` | Loss at the final coordinates, under the final update's weights |
| `num_iters_` | Resolved three-phase update counts |
| `neighbor_backend_`, `device_` | Selected neighbour method and JAX device; the default search records `"jax"` |
| `timings_` | Preprocessing, pair selection, initialisation, optimisation and total time in seconds |
| `intermediate_embeddings_` | Requested snapshots; empty when snapshots are disabled |
| `intermediate_steps_` | Completed update count for each stored snapshot |

Enable snapshots with `intermediate=True`. Use
`intermediate_snapshots=(0, 100, 200, 450)` to choose stages explicitly for the  default schedule. If omitted, the estimator selects its default snapshot schedule and includes the final step. Step zero is the initial map.
`verbose=True` prints stage timings after fitting.

After `transform`, `transform_loss_history_` and `transform_seconds_` describe that call. The training map remains fixed.

## Supply fixed pairs

For a controlled experiment, pass all three pair arrays together. Each must contain integer row indices with shape `(n_pairs, 2)`. Self-pairs and indices outside the dataset are rejected. Empty mid-near and further groups are allowed.

After fitting `model` to `X`, its pairs and start can be reused:

```python
controlled = PaCMAP(
    pair_neighbors=model.pair_neighbors_,
    pair_MN=model.pair_MN_,
    pair_FP=model.pair_FP_,
    random_state=42,
)
Y_again = controlled.fit_transform(X, init=model.initial_embedding_)
```

Keep the other settings unchanged when testing numerical agreement. On very small datasets, generated pair counts are capped by the available points. Further pairs are empty if there are no available non-neighbours.

## Loss functions

`pacmap_loss` and `phase_weights` are also public imports:

```python
from jax_pacmap import pacmap_loss, phase_weights

weights = phase_weights(0, num_iters=(100, 100, 250))
loss = pacmap_loss(
    model.embedding_jax_,
    model.pair_neighbors_,
    model.pair_MN_,
    model.pair_FP_,
    weights,
)
```

Weights are ordered as near, mid-near and further. `pacmap_loss` is differentiable with respect to coordinates for fixed pairs. The complete estimator is not differentiable through neighbour selection. The [method guide](how-it-works.md) gives the loss and weight schedule.

## Supported inputs

This release accepts dense finite arrays. Sparse input, precomputed distance matrices, an inverse transform and the LocalMAP variant are not implemented. The estimator supports scikit-learn cloning and pipelines.
