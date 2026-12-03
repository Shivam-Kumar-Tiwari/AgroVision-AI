"""Render the report's training and dataset figures from the verified artifacts."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm

from build_academic import MEDIA, make_figures
from full_evidence import read_evidence


def main():
    evidence = read_evidence()
    full = evidence["experiments"]["FULL"]
    quick_cnn = evidence["experiments"]["QUICK"]["models"]["custom_cnn"]
    archived = evidence["baseline"]["confusion_matrix"]["matrix"]
    MEDIA.mkdir(parents=True, exist_ok=True)
    make_figures(full["models"], Path(full["path"]))
    for entries, filename in (
        ([(row["name"], row["matrix"]) for row in full["models"].values()], "full_confusions"),
        ([("Original Custom CNN", archived), ("Optimized QUICK CNN", quick_cnn["matrix"])], "cnn_confusion"),
    ):
        fig, axes = plt.subplots(1, len(entries), figsize=(9.3, 3.25), layout="constrained")
        max_count = max(max(map(max, matrix)) for _, matrix in entries)
        for axis, (name, matrix) in zip(axes, entries):
            heatmap = axis.imshow(matrix, cmap="Greens", norm=LogNorm(vmin=1, vmax=max_count))
            axis.set(title=name, xlabel="Predicted index", ylabel="True index")
            axis.tick_params(labelsize=8)
        fig.colorbar(heatmap, ax=axes, label="Images (log scale)", shrink=0.76)
        fig.savefig(MEDIA / f"{filename}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
