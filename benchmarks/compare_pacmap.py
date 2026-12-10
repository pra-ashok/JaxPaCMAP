"""Compare JaxPaCMAP with PaCMAP 0.8.0 on original paper datasets."""

import argparse
import importlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

from examples.mammoth import FIT_OPTIONS, save_mammoth_figure
from examples.paper_datasets import DATA_DIR, DATASETS, MAMMOTH_SHA256, load_paper_dataset
from jax_pacmap import PaCMAP
from jax_pacmap._optim import optimize_embedding


def _time_fits(make_model, X, repeats):
    runs = []
    for _ in range(repeats + 1):
        model = make_model()
        data = X.copy()
        start = perf_counter()
        embedding = model.fit_transform(data, init="pca")
        runs.append(
            {
                "fit_seconds": perf_counter() - start,
                "stages_seconds": getattr(model, "timings_", None),
            }
        )
    return model, embedding, {"first_fit": runs[0], "repeat_fits": runs[1:]}


def _quality_scores(X, embeddings, sample_size, seed):
    rng = np.random.default_rng(seed)
    subset = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    X_sample = X[subset].astype(np.float32)
    source_distances = pairwise_distances(X_sample)
    source_pair_distances = squareform(source_distances, checks=False)
    candidates = rng.integers(0, len(subset), size=(12000, 3))
    distinct = (candidates[:, 0] != candidates[:, 1]) & (candidates[:, 0] != candidates[:, 2])
    distinct &= candidates[:, 1] != candidates[:, 2]
    anchor, b, c = candidates[distinct][:10000].T
    source_order = np.sign(source_distances[anchor, b] - source_distances[anchor, c])

    scores = {}
    for method, embedding in embeddings.items():
        reduced = embedding[subset]
        low_distances = pairwise_distances(reduced)
        reduced_order = np.sign(low_distances[anchor, b] - low_distances[anchor, c])
        scores[method] = {
            "trustworthiness_at_10": float(
                trustworthiness(source_distances, reduced, n_neighbors=10, metric="precomputed")
            ),
            "pairwise_distance_spearman": float(
                spearmanr(source_pair_distances, squareform(low_distances, checks=False)).statistic
            ),
            "random_triplet_accuracy": float(np.mean(source_order == reduced_order)),
        }
    return {"sample_points": len(subset), "triplet_count": len(anchor), "scores": scores}


def _reference_optimizer(module, initial, pairs, phases, milestones):
    initial = initial.copy()
    first_moment = np.zeros_like(initial)
    second_moment = np.zeros_like(initial)
    losses = np.empty(sum(phases), dtype=np.float32)
    snapshots = []
    for step in range(sum(phases)):
        mid_near, neighbor, further = module.find_weight(1000.0, step, num_iters=phases)
        gradient = module.pacmap_grad(initial, *pairs, neighbor, mid_near, further)
        losses[step] = gradient[-1, 0]
        module.update_embedding_adam(
            initial, gradient, first_moment, second_moment, 0.9, 0.999, 1.0, step
        )
        if step + 1 in milestones:
            snapshots.append(initial.copy())
    return losses, np.stack(snapshots)


def _optimizer_comparison(reference_module, model):
    phases = tuple(model.num_iters_)
    milestones = (1, phases[0], sum(phases[:2]), sum(phases))
    initial = np.ascontiguousarray(model.initial_embedding_, dtype=np.float32)
    pairs = tuple(
        np.ascontiguousarray(pair_set, dtype=np.int32)
        for pair_set in (model.pair_neighbors_, model.pair_MN_, model.pair_FP_)
    )
    inputs = jax.device_put((initial, *pairs), model.device_)
    jax.block_until_ready(inputs)
    start = perf_counter()
    optimizer = optimize_embedding.lower(
        *inputs, num_iters=phases, snapshot_steps=milestones
    ).compile()
    compilation_seconds = perf_counter() - start
    start = perf_counter()
    result = jax.block_until_ready(optimizer(*inputs))
    jax_execution_seconds = perf_counter() - start
    start = perf_counter()
    reference_losses, reference_snapshots = _reference_optimizer(
        reference_module, initial, pairs, phases, milestones
    )
    reference_execution_seconds = perf_counter() - start

    losses = np.asarray(result.loss_history, dtype=np.float64)
    differences = np.asarray(result.snapshots, dtype=np.float64) - reference_snapshots
    return {
        "initialization": "Identical float32 PCA coordinates from the JaxPaCMAP fit",
        "pairs": {
            "neighbors": len(pairs[0]),
            "mid_near": len(pairs[1]),
            "further": len(pairs[2]),
        },
        "jax_lower_and_compile_seconds": compilation_seconds,
        "jax_execution_seconds": jax_execution_seconds,
        "reference_execution_seconds": reference_execution_seconds,
        "initial_loss": {"jax": float(losses[0]), "reference": float(reference_losses[0])},
        "initial_loss_relative_error": float(
            abs(losses[0] - reference_losses[0]) / abs(reference_losses[0])
        ),
        "coordinate_rmse_by_updates": {
            str(step): float(np.sqrt(np.mean(error**2)))
            for step, error in zip(milestones, differences)
        },
        "last_pre_update_loss": {
            "jax": float(losses[-1]),
            "reference": float(reference_losses[-1]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="mammoth")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("results/comparison"))
    parser.add_argument("--max-points", type=int, help="Embed a reproducible subset of the input.")
    parser.add_argument(
        "--metric-sample",
        type=int,
        default=1000,
        help="Number of evaluation points. Distance metrics use quadratic memory.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1, help="BLAS and Numba thread limit.")
    parser.add_argument("--warm-repeats", type=int, default=2)
    parser.add_argument(
        "--neighbor-backend",
        choices=("jax", "sklearn", "pynndescent"),
        default="jax",
        help="JaxPaCMAP neighbour search method (default: jax).",
    )
    args = parser.parse_args()
    if args.metric_sample < 22 or args.max_points is not None and args.max_points < 22:
        parser.error("--metric-sample and --max-points must permit at least 22 points.")
    if args.threads < 1 or args.warm_repeats < 0:
        parser.error("--threads must be positive and --warm-repeats must be nonnegative.")

    import numba
    import pacmap

    reference_version = version("pacmap")
    if reference_version != "0.8.0":
        parser.error(
            'This benchmark requires pacmap==0.8.0. Install with pip install -e ".[benchmark]".'
        )
    if args.threads > numba.config.NUMBA_NUM_THREADS:
        parser.error(f"Numba permits at most {numba.config.NUMBA_NUM_THREADS} threads.")
    numba.set_num_threads(args.threads)
    reference_module = importlib.import_module("pacmap.pacmap")
    X, _ = load_paper_dataset(args.dataset, args.data_dir)
    source_count = len(X)
    indices = np.arange(source_count)
    if args.max_points is not None and args.max_points < source_count:
        indices = np.sort(
            np.random.default_rng(args.seed).choice(indices, args.max_points, replace=False)
        )
        X = X[indices]
    X = np.asarray(X, dtype=np.float32, order="C")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=args.threads):
        print(f"Fitting JaxPaCMAP on {len(X):,} {args.dataset} points", flush=True)
        model, jax_embedding, jax_timings = _time_fits(
            lambda: PaCMAP(
                **FIT_OPTIONS, random_state=args.seed, neighbor_backend=args.neighbor_backend
            ),
            X,
            args.warm_repeats,
        )
        print(f"Fitting PaCMAP {reference_version} with Annoy", flush=True)
        _, reference_embedding, reference_timings = _time_fits(
            lambda: pacmap.PaCMAP(**FIT_OPTIONS, random_state=args.seed), X, args.warm_repeats
        )
        embeddings = {"JaxPaCMAP": jax_embedding, "PaCMAP 0.8.0": reference_embedding}
        print("Checking the optimizer with identical coordinates and pairs", flush=True)
        optimizer = _optimizer_comparison(reference_module, model)
        quality = _quality_scores(X, embeddings, args.metric_sample, args.seed)

    report = {
        "dataset": args.dataset,
        "source_points": source_count,
        "fit_points": len(X),
        "features": X.shape[1],
        "seed": args.seed,
        "parameters": FIT_OPTIONS,
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "jax": jax.__version__,
            "jaxlib": version("jaxlib"),
            "jax_device": str(model.device_),
            "numpy": np.__version__,
            "numba": numba.__version__,
            "scikit_learn": version("scikit-learn"),
            "pacmap_reference": reference_version,
            "blas_and_numba_thread_limit": args.threads,
            "jax_and_annoy_threads": "Not limited by --threads; no CPU affinity pinned",
        },
        "full_pipeline": {
            "jax": {"neighbor_backend": model.neighbor_backend_, **jax_timings},
            "reference": {"neighbor_backend": "annoy", **reference_timings},
        },
        "quality": quality,
        "fixed_pairs_optimizer": optimizer,
    }
    if args.dataset == "mammoth":
        report["data_sha256"] = MAMMOTH_SHA256
        save_mammoth_figure(X, embeddings, args.output_dir / "mammoth.png")
    for name, values in (
        ("jax_embedding", jax_embedding),
        ("reference_embedding", reference_embedding),
    ):
        np.save(args.output_dir / f"{name}.npy", values)
    np.save(args.output_dir / "source_indices.npy", indices)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(f"Saved the report and embeddings to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
