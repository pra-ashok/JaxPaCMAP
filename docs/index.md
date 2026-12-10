# JaxPaCMAP

Authors: [Pratik Patil](https://pratik.avxcel.com/)

A dataset may describe each observation with hundreds of measurements. That is useful for analysis, but difficult to picture. JaxPaCMAP reduces those measurements to a map, usually with two coordinates per observation.

The method aims to keep similar observations nearby while retaining some of the relationships between more distant points. The resulting coordinates are called an **embedding**. They help you explore structure, but cannot preserve
every distance in the original data.

JaxPaCMAP implements the [PaCMAP method](https://www.jmlr.org/papers/v22/20-1061.html) with JAX. JAX compiles the numerical updates so they can run on a CPU or a compatible accelerator. The package provides the familiar `fit_transform` interface used by scikit-learn. It is an independent implementation of PaCMAP.

## From measurements to a map

Begin with [installation](installation.md), then make your [first embedding](quickstart.md) using flower measurements. That example shows the expected input, the returned coordinates and a labelled plot.

Once you have a map, [how PaCMAP works](how-it-works.md) explains why points move
closer together or further apart. [Working with your data](usage.md) then covers scaling, settings and adding new observations to a fitted map.

## From a map to evidence

A convincing plot needs more than a recognisable shape. The [results](VALIDATION.md) compare local relationships, broader distance patterns and numerical agreement with PaCMAP 0.8.0. They also show the variation in the recorded CPU timings.

For your own comparisons, follow the [benchmark guide](benchmarks.md). For larger datasets or accelerators, read [devices and larger datasets](performance.md) before choosing a neighbour search method.

When using JaxPaCMAP in research, [cite both the software and the PaCMAP paper](citation.md).
