"""Plot retrieval quality and query latency from the summary CSV files."""

import csv

from matplotlib import pyplot as plt

from benchmark import MEASURES, ROOT


LABELS = ("Recall@1", "Recall@3", "Recall@5", "MRR", "NDCG@3")
COLORS = ("#29648A", "#2C7C58", "#9A4D32")


def main() -> None:
    plt.switch_backend("Agg")
    results = ROOT / "results"
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    axes[1, 1].sharex(axes[0, 1])
    for row_index, split in enumerate(("dev", "test")):
        with (results / f"{split}_summary.csv").open(newline="") as source:
            methods = list(csv.DictReader(source))
        quality, latency = axes[row_index]
        positions = range(len(LABELS))
        series = zip(methods, COLORS, strict=True)
        for index, (method, color) in enumerate(series):
            quality.bar(
                [p + (index - 1) * 0.25 for p in positions],
                [float(method[key]) for key in MEASURES],
                width=0.24,
                color=color,
                label=method["method"],
            )
            p50 = float(method["latency_p50_ms"])
            p95 = float(method["latency_p95_ms"])
            latency.hlines(index, p50, p95, color=color, linewidth=2)
            latency.scatter(p50, index, color=color, marker="o", zorder=3)
            latency.scatter(p95, index, color=color, marker="|", zorder=3)

        name = "Development" if split == "dev" else "Test"
        quality.set(title=f"{name} quality", ylim=(0, 1.08))
        quality.set_xticks(positions, LABELS)
        quality.grid(axis="y", alpha=0.25)
        latency.set(title=f"{name} latency", xscale="log")
        latency.set_xlabel("ms (log scale)")
        latency.set_yticks(range(len(methods)), [m["method"] for m in methods])
        latency.grid(axis="x", alpha=0.25)
        latency.invert_yaxis()

    axes[0, 0].legend(loc="upper left", ncols=3, frameon=False, fontsize=9)
    figure.suptitle("Page retrieval benchmark | latency from p50 to p95")
    figure.savefig(results / "comparison.png", dpi=180)


if __name__ == "__main__":
    main()
