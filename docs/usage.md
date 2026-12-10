# Working with your data

Start with a dense numeric array shaped `(observations, features)`. Rows must contain finite values, so handle missing measurements before fitting. The estimator copies its input rather than modifying it.

## Choose meaningful distances

Distances reflect the units of your measurements. A feature measured in thousands can dominate one measured in fractions. Where features should carry
comparable weight, standardise them before fitting:

```python
from sklearn.datasets import load_iris
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from jax_pacmap import PaCMAP

X, _ = load_iris(return_X_y=True)
pipeline = make_pipeline(
    StandardScaler(),
    PaCMAP(random_state=42, neighbor_backend="jax"),
)
Y = pipeline.fit_transform(X)
```

`StandardScaler` centres each feature and scales it to unit variance. Use it when that choice makes sense for your measurements. It can remove meaningful differences in magnitude if applied without considering the data.

JaxPaCMAP also performs internal preprocessing. With `apply_pca=True`, inputs with more than 100 features are reduced to at most 100 principal components. Principal component analysis (PCA) finds directions that capture variation in the measurements. Otherwise, the input is rescaled by a single overall range and centred. That overall rescaling does not balance individual feature units.

## Adjust the fit

The defaults are a useful starting point. Change one setting at a time and compare maps with the same seed:

| Setting | Default | Meaning |
| --- | --- | --- |
| `n_components` | `2` | Number of map coordinates per observation |
| `n_neighbors` | `10` | Near pairs per observation |
| `MN_ratio` | `0.5` | Mid-near pair count relative to the near pair count |
| `FP_ratio` | `2.0` | Further pair count relative to the near pair count |
| `distance` | `"euclidean"` | Distance used when selecting pairs from the input |
| `lr` | `1.0` | Size of the Adam updates |
| `num_iters` | `(100, 100, 250)` | Updates in each of the three phases |
| `random_state` | `None` | Seed; set an integer for repeatable sampling |

Use a three-value tuple for `num_iters`. For compatibility with the reference API, `num_iters=250` means `(100, 100, 250)`, which is 450 updates in total.

`init="pca"` controls the initial map coordinates. It is separate from `apply_pca`, which controls preprocessing before pair selection. Random initialisation and explicit coordinate arrays are also supported. See the [Python reference](api.md) for their accepted forms.

## Add new observations

Fit a map on training observations, then place new observations relative to it. Here the split is random so it is not tied to the Iris dataset's species order:

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from jax_pacmap import PaCMAP

X, _ = load_iris(return_X_y=True)
train, new = train_test_split(X, test_size=0.2, random_state=42)
model = PaCMAP(random_state=42, neighbor_backend="jax")
Y_train = model.fit_transform(train)
Y_new = model.transform(new)
```

`transform` reuses the fitted preprocessing and holds the training map fixed. Each new point starts at the mean of its training neighbours' coordinates and moves towards those neighbours. New points do not repel one another, so this
does not behave like fitting the combined dataset again.

The neighbour index is rebuilt on each `transform` call. Pass new observations together where practical. Transforming a training row need not recover its original map coordinates.

## Inspect the fit

To retain selected stages, enable snapshots before fitting:

```python
model = PaCMAP(
    random_state=42,
    intermediate=True,
    intermediate_snapshots=(0, 100, 200, 450),
)
Y = model.fit_transform(X)
print(model.intermediate_embeddings_.shape)  # (4, 150, 2)
print(model.pair_counts_)
print(model.timings_)
```

Snapshot zero is the starting map; snapshot 450 follows the last update. `fit_transform` still returns only the final coordinates. `loss_history_`
records the loss before each update, while `final_loss_` uses the final coordinates and the final update's weights.

With the same data, seed, backend and software, CPU fits are repeatable. Different neighbour methods or devices can produce different maps. Compare their relationships and quality scores as well as their appearance.
