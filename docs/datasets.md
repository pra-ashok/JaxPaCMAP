# Datasets and sources

The examples use files from the original PaCMAP experiment repository. Mammoth is bundled with this source; the remaining datasets download when first used. The loader checks each file against a pinned SHA-256 checksum before reading it. A checksum identifies the expected file and detects changes to its bytes.

## Available datasets

| Loader name | Observations | Input features | Included locally | Recorded checks |
| --- | ---: | ---: | --- | --- |
| `mammoth` | 10,000 | 3 | Yes | Full fit and reference comparison with both exact neighbour backends |
| `coil20` | 1,440 | 16,384 | No | Full fit and reference comparison |
| `mnist` | 70,000 | 784 | No | File checksums and array shapes |
| `fashion-mnist` | 70,000 | 784 | No | File checksums and array shapes |
| `usps` | 9,298 | 256 | No | File checksums and array shapes |
| `20newsgroups` | 18,846 | 100 | No | File checksums and array shapes |

The feature counts describe the arrays before JaxPaCMAP's preprocessing. For example, COIL-20 has flattened image pixels; its default fit first reduces them to at most 100 principal components.

Run this from the project directory:

```python
from examples.paper_datasets import load_paper_dataset
from jax_pacmap import PaCMAP

X, labels = load_paper_dataset("coil20")
Y = PaCMAP(random_state=42).fit_transform(X)
```

`examples.paper_datasets` is a source helper rather than part of the installed `jax_pacmap` API. Labels are returned where available; Mammoth returns `None` because it is an unlabelled point cloud.

Only Mammoth and COIL-20 have complete embedding comparisons in the recorded results. The other checks establish that the expected files load with the expected shapes. They do not establish embedding quality or runtime.

## Mammoth provenance

The bundled file contains 10,000 three-dimensional points. It is the same file used by the [PaCMAP experiment script](https://github.com/YingfanWang/PaCMAP/blob/30d78f8b048bc254193d0a6150051fd38fbe20b1/experiments/run_experiments.py)
and is byte-identical to the copy in Andy Coenen and Adam Pearce's [*Understanding UMAP*](https://github.com/PAIR-code/understanding-umap/blob/master/raw_data/mammoth_3d.json).

Its SHA-256 checksum is:

```text
90791933d127a82a324189dbc914f6c6ddd2eebca6f99d44e5955543f6892edd
```

The underlying scan is the Smithsonian National Museum of Natural History's woolly mammoth skeleton, specimen USNM V23792. The Smithsonian marks the scan CC0. The sampled point cloud is redistributed with attribution from the Apache-2.0 PAIR and PaCMAP repositories. [Smithsonian record](https://www.si.edu/object/mammuthus-primigenius-blumbach%3Anmnhpaleobiology_3447777) ·
[PAIR licence](https://github.com/PAIR-code/understanding-umap/blob/master/LICENSE) ·
[PaCMAP licence](https://github.com/YingfanWang/PaCMAP/blob/master/LICENSE)

## Other dataset sources

The loader uses [PaCMAP experiment files](https://github.com/YingfanWang/PaCMAP/tree/30d78f8b048bc254193d0a6150051fd38fbe20b1/data)
at revision `30d78f8b048bc254193d0a6150051fd38fbe20b1`. Each underlying dataset retains its own attribution and usage terms:

| Dataset | Provider |
| --- | --- |
| COIL-20 | [Columbia University](https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php) |
| MNIST | [MNIST dataset](https://yann.lecun.com/exdb/mnist/) |
| Fashion-MNIST | [Zalando Research](https://github.com/zalandoresearch/fashion-mnist) |
| USPS | [LIBSVM dataset collection](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps) |
| 20 Newsgroups | [Dataset information](https://qwone.com/~jason/20Newsgroups/) |

These are comparisons on the authors' datasets using this release's settings. They do not reproduce the full experimental protocol of every figure in the [original paper](https://www.jmlr.org/papers/v22/20-1061.html).
