# Paper datasets

`mammoth_3d.json` contains the original 10,000-point, three-dimensional Mammoth scan used by the PaCMAP experiment. Its SHA-256 checksum is:

```text
90791933d127a82a324189dbc914f6c6ddd2eebca6f99d44e5955543f6892edd
```

The sampled points are byte-identical to the copy in Andy Coenen and Adam Pearce's *Understanding UMAP*. The underlying scan is the Smithsonian's woolly mammoth skeleton, specimen USNM V23792, marked CC0. The point cloud is redistributed from the Apache-2.0 PAIR and PaCMAP repositories with attribution.

- [PaCMAP source file](https://github.com/YingfanWang/PaCMAP/blob/4a6949f110520dfcb187d1dd18f768f81c386296/data/mammoth_3d.json)
- [Understanding UMAP source file](https://github.com/PAIR-code/understanding-umap/blob/master/raw_data/mammoth_3d.json)
- [Smithsonian record and usage terms](https://www.si.edu/object/mammuthus-primigenius-blumbach%3Anmnhpaleobiology_3447777)
- [PAIR licence](https://github.com/PAIR-code/understanding-umap/blob/master/LICENSE)
- [PaCMAP licence](https://github.com/YingfanWang/PaCMAP/blob/master/LICENSE)

The source helper also downloads checksum-verified copies of COIL-20, MNIST, Fashion-MNIST, USPS and 20 Newsgroups from a pinned PaCMAP repository revision. See [datasets and sources](../docs/datasets.md) for dimensions, validation scope
and each provider's usage terms.
