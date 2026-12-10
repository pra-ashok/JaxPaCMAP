# Results

A useful embedding should retain relationships in the data. To assess that, these recorded runs compare JaxPaCMAP with PaCMAP 0.8.0 on a skeleton point cloud and a collection of object images. Quality scores describe the resulting maps; a separate check compares the optimisers using identical inputs.

All runs used a CPU and seed 42. Each method fitted the complete dataset: 10,000 rows with 3 coordinates for Mammoth, and 1,440 rows with 16,384 pixel features for COIL-20. Default PCA preprocessing reduced COIL-20 to at most 100
components before pair selection. Both methods used 10 near neighbours, `MN_ratio=0.5`, `FP_ratio=2.0`, PCA initialisation and 450 updates split into `(100, 100, 250)` phases.

## Embedding quality

Each score examines a different aspect of the map:

| Score | What it asks | How to read it |
| --- | --- | --- |
| Trustworthiness at 10 | Do the map's ten nearest neighbours also belong nearby in the input? | Higher is better; 1 means no penalty for false neighbours |
| Distance Spearman correlation | Does the ordering of pairwise distances agree between the input and map? | Higher is better; 1 means matching ranks, while values near 0 indicate little rank agreement |
| Triplet agreement | For an anchor and two other points, does the map preserve which is closer? | Higher is better; 1 means all sampled comparisons agree |

The scores use the same seeded sample of 1,000 fitted rows for both methods. Trustworthiness finds neighbours within that sample, rather than across the whole fitted dataset. Spearman correlation uses all pairwise distances in the
sample. Triplet agreement uses 10,000 sampled triples of distinct rows, following the criterion in Section 8.1 of the [PaCMAP paper](https://www.jmlr.org/papers/v22/20-1061.html).

| Dataset | Implementation | Trustworthiness at 10 | Distance Spearman | Triplet agreement |
| --- | --- | ---: | ---: | ---: |
| Mammoth | JaxPaCMAP | 0.987465 | 0.867999 | 0.859200 |
| Mammoth | PaCMAP 0.8.0 | 0.983028 | 0.872978 | 0.867000 |
| COIL-20 | JaxPaCMAP | 0.982761 | 0.367647 | 0.642000 |
| COIL-20 | PaCMAP 0.8.0 | 0.984334 | 0.391573 | 0.642600 |

Both implementations retain local relationships well in these samples. COIL-20 has much lower distance correlation than Mammoth despite its high
trustworthiness. This shows why good local groups do not establish that the whole map preserves distances. The small differences between implementations vary by metric; these single-seed results do not establish a general accuracy
advantage.

The Mammoth run using exact JAX neighbours gave the same quality scores as the scikit-learn run. Their saved embeddings are byte-identical in this
recorded environment. This does not guarantee identical results on other hardware, datasets or software versions.

[![The original Mammoth point cloud beside JaxPaCMAP and reference PaCMAP maps](assets/mammoth-comparison.png)](assets/mammoth-comparison.png)

*All panels colour points by their original X coordinate. The two-dimensional maps are centred, rotated and reflected for a common viewing orientation. These operations preserve distances; the saved arrays retain the original optimiser coordinates.*

## CPU timings

The table gives elapsed seconds for complete fits. Each subsequent fit uses a fresh estimator with the same data shape in the same process.

| Dataset and JaxPaCMAP search | Implementation | First fit (s) | Subsequent fits (s) |
| --- | --- | ---: | --- |
| Mammoth, sklearn | JaxPaCMAP | 3.384 | 4.691, 4.687 |
| Mammoth, sklearn | PaCMAP 0.8.0 | 7.512 | 8.436, 5.186 |
| Mammoth, JAX | JaxPaCMAP | 6.826 | 6.564, 4.630 |
| Mammoth, JAX | PaCMAP 0.8.0 | 7.105 | 7.229, 7.877 |
| COIL-20, sklearn | JaxPaCMAP | 3.428 | 2.385, 2.569 |
| COIL-20, sklearn | PaCMAP 0.8.0 | 4.416 | 3.098, 5.606 |

JaxPaCMAP's first fit can include device setup and compilation. Reference imports and compilation during import fall outside its fit timer. The
reference always uses Annoy, so the rows compare complete pipelines with different neighbour search methods.

These measurements came from a shared CPU environment. BLAS and Numba were limited to one thread; JAX/XLA and Annoy used separate worker pools, and CPU affinity was not pinned. The repeats show substantial variation. They do not
support a general speedup claim or establish GPU performance.

## Numerical agreement

To isolate the optimisation step, both optimisers received identical float32 starting coordinates and identical near, mid-near and further pairs. The table shows coordinate root mean square error (RMSE): the typical coordinate difference between the two outputs. No rotation or rescaling was applied.

| Dataset | After 1 update | After 100 updates | After 200 updates | After 450 updates |
| --- | ---: | ---: | ---: | ---: |
| Mammoth | 4.07605e-07 | 6.54104e-05 | 0.0110765 | 0.00462681 |
| COIL-20 | 2.44487e-07 | 5.6937e-05 | 0.000308444 | 0.000139758 |

The first updates agree closely. Differences can grow during later updates because float32 sums depend on their accumulation order and the optimisation is nonlinear. For Mammoth, the initial losses were 123180.984375 in JAX and
123170.937500 in the reference, a relative difference of about 0.0082%. Coordinate agreement and embedding quality answer different questions, so neither should replace the other.

The same fixed-input check measures compilation and execution separately. For the runs using scikit-learn neighbours, the optimiser timings were:

| Dataset | JAX compilation (s) | JAX execution (s) | Reference execution (s) |
| --- | ---: | ---: | ---: |
| Mammoth | 0.539 | 2.930 | 2.744 |
| COIL-20 | 0.903 | 0.590 | 0.343 |

Here the JAX execution time alone was longer than the reference time. This helps explain why complete-fit timings cannot be attributed solely to the optimisation loop. All execution timers wait for the numerical work to finish.

## Reports and scope

The tables are rounded from these recorded reports, which include settings, versions, pair counts and unrounded measurements:

- [Mammoth with scikit-learn neighbours](assets/reports/mammoth_sklearn.json)
- [Mammoth with JAX neighbours](assets/reports/mammoth_jax.json)
- [COIL-20 with scikit-learn neighbours](assets/reports/coil20.json)

The reports record Python 3.12.16, JAX and jaxlib 0.12.1, NumPy 2.3.5, scikit-learn 1.8.0, Numba 0.68.1 and reference PaCMAP 0.8.0 on `cpu:0`. These are the recorded benchmark versions, rather than a tested compatibility matrix for all supported versions.

MNIST, Fashion-MNIST, USPS and 20 Newsgroups have file and loader checks only; they do not have complete embedding benchmarks here. CUDA and ROCm speed, peak memory and reproducibility remain unmeasured. To repeat the measurements or change the sample size, follow the [comparison guide](benchmarks.md).
