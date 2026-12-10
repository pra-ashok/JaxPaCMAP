# How PaCMAP works

Imagine describing each flower by four measurements, then placing a dot for each flower on a sheet of paper. You want similar flowers to remain near one another, but you also want the broad arrangement to remain useful. A map that
gets the small groups right can still place those groups poorly relative to one another.

PaCMAP addresses this problem by choosing pairs of observations and adjusting their positions together. The three kinds of pair play different roles.

## Three kinds of pair

| Pair group | How it is chosen | Role in the map |
| --- | --- | --- |
| Near (`NN`) | Neighbours ranked using locally scaled distances | Keep similar observations close |
| Mid-near (`MN`) | The second closest of six randomly sampled candidates | Help organise the broader layout early in the fit |
| Further (`FP`) | Random observations outside the selected near neighbours | Discourage unrelated points from crowding together |

Local scaling adjusts distances using the spacing around each observation. This helps account for regions where points are more tightly packed than in others. Further pairs are sampled non-neighbours; they are not necessarily the
most distant observations.

By default, each observation has 10 near, 5 mid-near and 20 further pairs when enough observations are available. The pairs are fixed during a fit. The optimiser repeatedly moves the coordinates to reduce a **loss**: a numerical
penalty for the current arrangement.

## The loss

For a pair of map coordinates, define `d = 1 + squared distance`. The total
loss adds these contributions over the selected pairs:

```text
near:      w_NN × d / (10 + d)
mid-near:  w_MN × d / (10000 + d)
further:   w_FP × 1 / (1 + d)
```

The near and mid-near penalties become smaller when the pair moves closer together. The further penalty becomes smaller when the pair moves apart.
The weights control how strongly each group affects the next update.

## Why the weights change

PaCMAP first gives mid-near pairs a strong influence on the overall layout. It then balances the groups before refining local relationships:

| Phase | Default updates | Near weight | Mid-near weight | Further weight |
| --- | ---: | ---: | --- | ---: |
| Establish the layout | 100 | 2 | Falls from 1,000 towards 3 | 1 |
| Balance the layout | 100 | 3 | 3 | 1 |
| Refine local detail | 250 | 1 | 0 | 1 |

The 450 updates use Adam, an optimiser that adjusts each coordinate using its recent gradients. A gradient describes how a small coordinate change affects the loss. JaxPaCMAP compiles the complete update loop with JAX.

Because the weights change, the recorded loss is not one fixed quantity across all phases. A jump at a phase boundary does not by itself mean that the map has become worse.

## What a map can tell you

Reducing many measurements to two coordinates inevitably changes some relationships. A map can help locate neighbours, suggest groups and reveal
observations worth investigating. Distances between groups and empty regions need more care, because they depend on the method, settings and starting point.

The [results](VALIDATION.md) therefore assess both nearby relationships and broader distance patterns. For the original method and its experimental motivation, see [Wang et al. (2021)](https://www.jmlr.org/papers/v22/20-1061.html).
