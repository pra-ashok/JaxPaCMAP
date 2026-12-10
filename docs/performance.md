# Devices and larger datasets

A fit has two main costs: finding relationships in the input and updating the map coordinates. JAX runs the coordinate updates on one selected device.
Neighbour search also uses JAX by default, on the same device as the coordinate updates.

| Stage | Where it runs |
| --- | --- |
| Input checks, rescaling and PCA | CPU, using NumPy and scikit-learn |
| Neighbour search | Selected JAX device by default |
| Local scaling and random pair selection | CPU, using NumPy |
| Loss, gradients and Adam updates | Selected JAX device |

Selecting a GPU therefore does not move the whole fit onto it. The estimator uses one device per fit and does not split the work across multiple GPUs.

## Select a device

First check the devices visible to your [JAX installation](https://docs.jax.dev/en/latest/installation.html):

```python
import jax

print(jax.devices())
```

Use `device="cpu"` to select the CPU, `device="gpu"` for the first GPU or
`device="gpu:1"` for the second GPU. An unavailable device raises an error. `device=None`, the default, uses JAX's first available device.

For example, with `X` as your input array and a working GPU installation:

```python
from jax_pacmap import PaCMAP

model = PaCMAP(
    device="gpu",
    neighbor_backend="jax",
    knn_block_size=512,
    output_type="jax",
    random_state=42,
)
Y = model.fit_transform(X)
Y.block_until_ready()
print(model.device_)
```

`output_type="jax"` keeps the returned coordinates as a JAX array. The default is a NumPy array. CPU results are recorded in the [comparison](VALIDATION.md); GPU execution, speed and peak memory were not measured in those runs.

## Choose the neighbour search

| `neighbor_backend` | Search | When to consider it |
| --- | --- | --- |
| `"sklearn"` | Exact, on CPU | A clear baseline for small and medium inputs |
| `"jax"` (default) | Exact, in blocks on the selected JAX device | CPU or accelerator fits using JAX for search and coordinate updates |
| `"pynndescent"` | Approximate, on CPU; requires `.[ann]` | Larger inputs where exact search is too costly |
| `"auto"` | Selects a method automatically | General use when automatic selection is suitable |

`auto` first selects PyNNDescent for more than 20,000 observations if it is installed. Otherwise it selects JAX on a GPU or TPU, and scikit-learn on a CPU. Choose `auto` explicitly to use this selection rule. The default `jax` setting always uses JAX, including on a CPU.

`neighbor_backend` chooses the search method before fitting. `model.neighbor_backend_` records the method actually used; with the default setting it is `"jax"`. The trailing underscore marks a fitted attribute, rather than a separate search algorithm. Annoy is used only by the optional reference PaCMAP benchmark, not by JaxPaCMAP.

All three search methods accept Euclidean, Manhattan, cosine and angular distance. Angular distance here is `sqrt(2 × cosine distance)`. Map coordinates always use squared Euclidean distance in the loss.

## Plan for memory and runtime

Exact search compares each observation with the others. Doubling the number of observations therefore requires roughly four times as many distance comparisons at a fixed feature count. A faster device does not remove that growth.

The JAX search processes query rows in blocks instead of storing a complete distance matrix. It limits the main reduced distance block to about 64 MiB. This is not a limit on total memory: features, temporary arrays, neighbour selection, pairs and optimiser state also need space. Reduce `knn_block_size` if memory is tight, or try approximate search for a larger input.

The first fit may include device setup and compilation. Later fits with the same shapes may reuse compiled work, but can still vary in time. Measure the complete fit on your data and inspect `model.timings_` before deciding which stage needs attention. The [benchmark guide](benchmarks.md) explains the recorded timing procedure.
