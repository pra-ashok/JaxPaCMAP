# Compare with PaCMAP

The comparison runs JaxPaCMAP and PaCMAP 0.8.0 on the same dataset, measures map quality and records complete-fit timings. A separate numerical check gives both optimisers identical starting coordinates and pairs.

From the project directory, run:

```bash
python3 -m pip install '.[benchmark]'
python3 -m benchmarks.compare_pacmap --dataset mammoth --neighbor-backend sklearn --output-dir results/my_mammoth_cpu
python3 -m benchmarks.compare_pacmap --dataset mammoth --neighbor-backend jax --output-dir results/my_mammoth_jax
python3 -m benchmarks.compare_pacmap --dataset coil20 --neighbor-backend sklearn --output-dir results/my_coil20
```

Each run writes a JSON report, both embeddings and the original row indices. Use a separate directory for each run to preserve its files. Mammoth is
bundled; COIL-20 downloads on first use.

Read the [comparison guide](../docs/benchmarks.md) for metric definitions, timing conventions and options. The [results page](../docs/VALIDATION.md)
contains the recorded tables and explains their limits.
