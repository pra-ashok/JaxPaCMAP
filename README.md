# JaxPaCMAP

JaxPaCMAP turns data with many measurements into a two-dimensional map. Each point represents one observation. The map aims to place similar observations near each other, making patterns easier to explore.

The package implements [PaCMAP](https://www.jmlr.org/papers/v22/20-1061.html) with a JAX optimisation loop. It follows the scikit-learn interface and can run on a CPU or a compatible accelerator. This is an independent implementation.

## Install

Use Python 3.10 or newer. From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install .
```

For NVIDIA GPUs, use `python3 -m pip install '.[cuda12]'` or
`python3 -m pip install '.[cuda13]'`. The `cuda` extra selects CUDA 12.
Extras are also available for ROCm, TPU, Intel GPUs and Apple Metal; see the
[hardware installation guide](docs/installation.md#accelerator-support) for
their requirements and commands. The recorded benchmarks used CPUs; GPU
performance has not been measured.

## Make a first map

The Iris dataset contains four measurements for each of 150 flowers. This example reduces those measurements to two coordinates per flower:

```python
from sklearn.datasets import load_iris
from jax_pacmap import PaCMAP

X, species = load_iris(return_X_y=True)
model = PaCMAP(random_state=42, neighbor_backend="jax")
Y = model.fit_transform(X)

print(X.shape)  # (150, 4)
print(Y.shape)  # (150, 2)
```

Species labels are available for colouring a plot, but the model does not use them. A visible group is a pattern to investigate, rather than proof of a
separate class. The [first embedding guide](docs/quickstart.md) adds a plot and explains how to read it.

## Try the Mammoth example

The source includes the original 10,000-point Mammoth dataset used in the PaCMAP experiments. Run:

```bash
python3 -m pip install '.[examples]'
python3 -m examples.mammoth --output-dir results/my_mammoth
```

The [results page](docs/VALIDATION.md) compares JaxPaCMAP with PaCMAP 0.8.0 on Mammoth and COIL-20. It includes quality scores, CPU timings and a numerical comparison using identical inputs. These single-seed runs show similar quality
scores, with no consistent advantage across the measured scores.

## Read the documentation

Start with [installation](docs/installation.md) and the [first embedding](docs/quickstart.md), then read [how PaCMAP works](docs/how-it-works.md) to understand the map. The [data guide](docs/usage.md), [device guide](docs/performance.md) and
[Python reference](docs/api.md) cover larger inputs and further options.

The documentation site uses [MkDocs](https://www.mkdocs.org/). To preview it locally:

```bash
python3 -m pip install '.[docs]'
python3 -m mkdocs serve
```

Run `python3 -m mkdocs build --strict` to build the site in `site/`. The GitHub Actions workflow checks the site on pull requests and deploys changes from the default branch. Enable **GitHub Actions** under **Settings → Pages → Build and deployment** in the repository to use deployment.

The package workflow builds and tests distributions, then publishes them to
PyPI when a matching GitHub release is published. See the
[publishing guide](.github/RELEASING.md) for the PyPI and GitHub Pages setup.

## Citation

If you use JaxPaCMAP in research, please cite both the software and the original
PaCMAP paper:

1. Pratik Patil. *JaxPaCMAP: PaCMAP dimensionality reduction with JAX*.
   GitHub. [Repository](https://github.com/pra-ashok/JaxPaCMAP).
   Include the version used in your analysis.
2. Yingfan Wang, Haiyang Huang, Cynthia Rudin and Yaron Shaposhnik (2021).
   *Understanding How Dimension Reduction Tools Work: An Empirical Approach to
   Deciphering t-SNE, UMAP, TriMap, and PaCMAP for Data Visualization.*
   Journal of Machine Learning Research, 22(201), 1–73.
   [Paper](https://www.jmlr.org/papers/v22/20-1061.html).

[BibTeX for both citations](docs/assets/citations.bib) ·
[Software citation metadata](CITATION.cff)

Code is licensed under [Apache-2.0](LICENSE). Dataset attribution and separate usage terms are listed in [datasets and sources](docs/datasets.md) and [NOTICE](NOTICE).
