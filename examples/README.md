# Examples

Start with the Mammoth scan to see how a three-dimensional shape becomes a
two-dimensional map. All 10,000 points are bundled with the source.

From the project directory, run:

```bash
python3 -m pip install '.[examples]'
python3 -m examples.mammoth --output-dir results/my_mammoth
```

The example creates a figure and a NumPy array of map coordinates. It uses
10 near neighbours, `MN_ratio=0.5`, `FP_ratio=2.0`, seed 42 and 450 updates.
The figure colours points by their original X coordinate. It rotates and
reflects the map for a comparable view; saved coordinates are unchanged.

The example uses exact JAX neighbour search by default. To compare it with
exact scikit-learn search, choose a separate output directory:

```bash
python3 -m examples.mammoth --neighbor-backend sklearn --output-dir results/my_mammoth_sklearn
```

The [first embedding guide](../docs/quickstart.md) begins with a smaller flower
dataset and explains how to read a map. The [dataset guide](../docs/datasets.md)
covers COIL-20 and the other paper datasets. For measured quality scores and
CPU timings, see the [results](../docs/VALIDATION.md).
