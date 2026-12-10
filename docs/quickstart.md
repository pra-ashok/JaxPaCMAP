# Your first embedding

The Iris dataset describes 150 flowers using four measurements: sepal length, sepal width, petal length and petal width. We will turn those four measurements into a two-dimensional map, then colour each point by species.

## Fit the measurements

After [installing the package](installation.md), run:

```python
from sklearn.datasets import load_iris
from jax_pacmap import PaCMAP

X, species = load_iris(return_X_y=True)
model = PaCMAP(random_state=42, neighbor_backend="jax")
Y = model.fit_transform(X)

print(X.shape)  # (150, 4)
print(Y.shape)  # (150, 2)
```

Each row of `X` is one flower and each column is a measurement. Each row of `Y` contains the two map coordinates for the same flower. The row order stays the same. The model uses measurements alone; species labels do not affect the fit.

`random_state=42` fixes the seed for sampling and starting coordinates. `neighbor_backend="jax"` uses the default exact JAX neighbour search on the selected device. The first fit also includes JAX compilation, so it may take longer than later fits.

## Draw the map

Install plotting support with `python3 -m pip install '.[examples]'`, then continue in the same Python session:

```python
import matplotlib.pyplot as plt

names = load_iris().target_names
for label, name in enumerate(names):
    selected = species == label
    plt.scatter(Y[selected, 0], Y[selected, 1], label=name, s=24)

plt.xlabel("Embedding coordinate 1")
plt.ylabel("Embedding coordinate 2")
plt.gca().set_aspect("equal", adjustable="datalim")
plt.legend(title="Species")
plt.tight_layout()
plt.show()
```

Points close together represent flowers that the method places near one another. Compare the colours to see whether those relationships agree with species labels. The axes have no physical units, and their orientation has no scientific meaning. A rotated map can show the same relationships.

A separated group is a reason to examine the original measurements. The plot alone does not establish a biological class or prove that a gap exists in the original data.

## Try a larger example

From the project directory, run the bundled Mammoth example:

```bash
python3 -m examples.mammoth --output-dir results/my_mammoth
```

This uses all 10,000 points from a three-dimensional skeleton scan. It produces
`mammoth.png` and `jax_mammoth_embedding.npy` in the chosen directory. No dataset download is needed. The [results page](VALIDATION.md) shows the reference comparison for this dataset.

To understand the choices behind these maps, continue with [how PaCMAP works](how-it-works.md).
