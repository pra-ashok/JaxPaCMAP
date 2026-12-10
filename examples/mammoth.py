"""Embed all 10,000 points in the PaCMAP paper's Mammoth dataset."""

import argparse
from pathlib import Path

import numpy as np

from examples.paper_datasets import DATA_DIR, load_paper_dataset
from jax_pacmap import PaCMAP


FIT_OPTIONS = {
    "n_neighbors": 10,
    "MN_ratio": 0.5,
    "FP_ratio": 2.0,
    "num_iters": (100, 100, 250),
}


def save_mammoth_figure(points, embeddings, path):
    """Plot the source and embeddings using the same source-position color scale."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colors, pyplot as plt
    from matplotlib.cm import ScalarMappable

    palette = colors.LinearSegmentedColormap.from_list(
        "mammoth_position", ["#412785", "#853187", "#ce4e61", "#eeb740"]
    )
    scale = colors.Normalize(vmin=points[:, 0].min(), vmax=points[:, 0].max())
    text = "#222034"
    figure = plt.figure(figsize=(4.0 * (len(embeddings) + 1), 4.7), facecolor="white")
    panels = figure.add_gridspec(
        1, len(embeddings) + 1, left=0.04, right=0.96, top=0.82, bottom=0.20
    )
    figure.text(
        0.04,
        0.94,
        "Mammoth",
        color=text,
        fontsize=21,
        fontweight="bold",
    )
    figure.text(
        0.04,
        0.88,
        f"{len(points):,} points from the PaCMAP paper",
        color="#605b6e",
        fontsize=10,
    )

    pane = figure.add_subplot(panels[0], projection="3d")
    # Put the specimen's vertical coordinate on the vertical plotting axis.
    pane.scatter(
        points[:, 0],
        points[:, 2],
        points[:, 1],
        c=points[:, 0],
        cmap=palette,
        norm=scale,
        s=1.7,
        linewidths=0,
        depthshade=False,
    )
    pane.set_box_aspect(np.ptp(points[:, [0, 2, 1]], axis=0))
    pane.set_proj_type("ortho")
    pane.view_init(elev=9, azim=-100)
    pane.set_axis_off()
    pane.set_title("Original point cloud · 3D", loc="left", color=text, fontsize=11)

    source_plane = points[:, :2] - points[:, :2].mean(axis=0)
    for column, (label, embedding) in enumerate(embeddings.items(), start=1):
        pane = figure.add_subplot(panels[column])
        centered = embedding - embedding.mean(axis=0)
        # Rotation and reflection make free embedding orientations easier to compare.
        u, _, vt = np.linalg.svd(centered.T @ source_plane)
        oriented = centered @ (u @ vt)
        pane.scatter(
            oriented[:, 0],
            oriented[:, 1],
            c=points[:, 0],
            cmap=palette,
            norm=scale,
            s=1.7,
            linewidths=0,
        )
        pane.set_aspect("equal", adjustable="datalim")
        pane.set_axis_off()
        pane.set_title(f"{label} · 2D", loc="left", color=text, fontsize=11)

    cax = figure.add_axes([0.04, 0.103, 0.26, 0.017])
    colorbar = figure.colorbar(
        ScalarMappable(norm=scale, cmap=palette),
        cax=cax,
        orientation="horizontal",
        ticks=[float(points[:, 0].min()), float(points[:, 0].max())],
        format="%.0f",
    )
    colorbar.ax.tick_params(labelsize=8, length=0, colors="#605b6e")
    colorbar.outline.set_visible(False)
    colorbar.set_label("Original X coordinate", color="#605b6e", fontsize=8)
    figure.savefig(path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("results/mammoth"))
    parser.add_argument(
        "--neighbor-backend",
        choices=("jax", "sklearn", "pynndescent"),
        default="jax",
        help="Neighbour search method (default: jax).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    points, _ = load_paper_dataset("mammoth", args.data_dir)
    model = PaCMAP(**FIT_OPTIONS, random_state=args.seed, neighbor_backend=args.neighbor_backend)
    embedding = model.fit_transform(points, init="pca")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "jax_mammoth_embedding.npy", embedding)
    save_mammoth_figure(points, {"JaxPaCMAP": embedding}, args.output_dir / "mammoth.png")
    print(f"Embedded {len(points):,} Mammoth points on {model.device_}.")
    print(f"Fit completed in {model.timings_['total']:.2f}s, including initial JAX compilation.")
    print(f"Saved the embedding and figure to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
