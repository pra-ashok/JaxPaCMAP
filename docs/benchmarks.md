# Reproduce the comparison

The benchmark asks two separate questions. Do the complete implementations produce useful maps? Do their optimisers agree when given identical starting coordinates and pairs? Keeping these questions separate helps explain why different final maps need not indicate a numerical error.

## Run the datasets

From the project directory, install the comparison dependencies:

```bash
python3 -m pip install '.[benchmark]'
```

The extra pins the reference implementation to PaCMAP 0.8.0. JaxPaCMAP now defaults to JAX neighbour search. The commands below specify each backend explicitly to reproduce the recorded configurations. Run the three configurations used in the [results](VALIDATION.md):

```bash
python3 -m benchmarks.compare_pacmap --dataset mammoth --neighbor-backend sklearn --output-dir results/my_mammoth_cpu
python3 -m benchmarks.compare_pacmap --dataset mammoth --neighbor-backend jax --output-dir results/my_mammoth_jax
python3 -m benchmarks.compare_pacmap --dataset coil20 --neighbor-backend sklearn --output-dir results/my_coil20
```

Mammoth is bundled; COIL-20 downloads on first use. Both methods use 10 near neighbours, a mid-near ratio of 0.5, a further ratio of 2, PCA initialisation, seed 42 and `(100, 100, 250)` updates. The reference uses Annoy to find neighbours; JaxPaCMAP uses the selected backend. Each method builds its own pairs, so this comparison includes differences in pair selection.

Each run writes `report.json`, both embedding arrays and `source_indices.npy`. The indices identify the original dataset rows. Mammoth runs also create a comparison figure. Use a different output directory to keep each run; reusing a directory replaces files with the same names.

## Understand the measurements

The complete-fit timer includes preprocessing, pair construction, initialisation and optimisation. The first JAX fit may also include device setup and compilation. Two subsequent fits use fresh estimators with the same data shape in the same process. Reference imports and compilation during import are outside its fit timer.

`--threads`, which defaults to 1, limits BLAS and Numba threads. It does not control the separate JAX/XLA or Annoy worker pools, and the benchmark does not pin CPU affinity. Timing comparisons therefore describe the configured pipelines on that machine, rather than isolating one numerical kernel.

Quality scores use the same seeded sample of up to 1,000 fitted rows for both methods. The [results page](VALIDATION.md#embedding-quality) explains each score. These scores use Euclidean distances in the supplied data and the maps.

The separate optimiser check supplies identical float32 coordinates and all three directed pair arrays to both optimisers. It records losses and coordinate differences after 1, 100, 200 and 450 updates. JAX compilation is timed separately, and device execution finishes before the execution timer stops.

## Change the scale

For a smaller trial, add `--max-points 1000`. This changes the fitted dataset to a reproducible subset. By contrast, `--metric-sample` changes only the number of fitted rows used for scoring. Pairwise scoring uses memory that grows with the square of this sample size.

Use `python3 -m benchmarks.compare_pacmap --help` to see the available datasets and options. Keep the seed, fitted rows, software versions and neighbour backend with any reported result so others can interpret the comparison.
