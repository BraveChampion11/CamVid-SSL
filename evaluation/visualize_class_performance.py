import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "evaluation/test_results/test_results_per_class.csv"
OUTPUT_DIR = ROOT / "evaluation/visualizations/performance/classwise"

BUDGETS = [10, 20, 30]
SEEDS = [0, 1, 2]

# Descending approximate pixel-frequency order.
# Confirm Sky and Tree positions against your exact training-pixel counts.
CLASS_ORDER = [
    "Road",
    "Building",
    "Sky",
    "Tree",
    "Car",
    "Sidewalk",
    "Fence",
    "Column_Pole",
    "Pedestrian",
    "Bicyclist",
    "SignSymbol",
]

METRICS = {
    "IoU": {
        "column": "IoU",
        "filename": "paired_iou_difference",
        "ylabel": "Mean IoU difference (percentage points)",
    },
    "Boundary F1": {
        "column": "Boundary_F1",
        "filename": "paired_boundary_f1_difference",
        "ylabel": "Mean Boundary F1 difference (percentage points)",
    },
}


def load_results():
    results = {}

    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)

        required = {
            "method", "seed", "budget",
            "class_name", "IoU", "Boundary_F1"
        }

        if not required.issubset(reader.fieldnames):
            raise ValueError(
                f"Missing CSV columns: {required - set(reader.fieldnames)}"
            )

        for row in reader:
            key = (
                row["method"].strip(),
                int(row["seed"]),
                int(row["budget"]),
                row["class_name"].strip(),
            )

            if key in results:
                raise ValueError(f"Duplicate record: {key}")

            results[key] = {
                "IoU": float(row["IoU"]),
                "Boundary_F1": float(row["Boundary_F1"]),
            }

    return results


def calculate_paired_differences(results, metric):
    differences = defaultdict(list)

    for budget in BUDGETS:
        for class_name in CLASS_ORDER:
            for seed in SEEDS:
                sup_key = ("Supervised", seed, budget, class_name)
                mt_key = ("Mean Teacher", seed, budget, class_name)

                if sup_key not in results or mt_key not in results:
                    raise ValueError(
                        f"Missing paired record: {budget}% / "
                        f"{class_name} / seed {seed}"
                    )

                delta = (
                    results[mt_key][metric] -
                    results[sup_key][metric]
                ) * 100

                differences[(budget, class_name)].append(delta)

    return differences


def plot_metric(results, metric_name, config):
    differences = calculate_paired_differences(
        results,
        config["column"]
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(20, 7),
        sharey=True
    )

    all_values = [
        value
        for values in differences.values()
        for value in values
    ]

    # Tight, symmetric range around zero, based on observed differences.
    max_abs = max(abs(v) for v in all_values)
    limit = np.ceil((max_abs + 2) / 5) * 5

    seed_markers = ["o", "s", "^"]
    seed_offsets = [-0.18, 0.0, 0.18]

    for ax, budget in zip(axes, BUDGETS):
        x = np.arange(len(CLASS_ORDER))

        for seed_index, seed in enumerate(SEEDS):
            values = [
                differences[(budget, class_name)][seed_index]
                for class_name in CLASS_ORDER
            ]

            ax.scatter(
                x + seed_offsets[seed_index],
                values,
                marker=seed_markers[seed_index],
                s=35,
                label=f"Seed {seed}",
                zorder=3,
            )

        means = [
            np.mean(differences[(budget, class_name)])
            for class_name in CLASS_ORDER
        ]

        ax.scatter(
            x,
            means,
            marker="D",
            s=65,
            facecolors="none",
            edgecolors="black",
            linewidths=1.5,
            label="Mean",
            zorder=4,
        )

        ax.axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=1,
        )

        # SignSymbol has zero for both methods at all seeds.
        sign_index = CLASS_ORDER.index("SignSymbol")
        ax.annotate(
            "0",
            (sign_index, 0),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

        ax.set_title(f"{budget}% labelled data", fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(
            CLASS_ORDER,
            rotation=55,
            ha="right",
            fontsize=9,
        )

        ax.set_ylim(-limit, limit)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.set_axisbelow(True)

    axes[0].set_ylabel(config["ylabel"], fontsize=12)

    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = OUTPUT_DIR / f"{config['filename']}.pdf"
    svg_path = OUTPUT_DIR / f"{config['filename']}.svg"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {pdf_path}")
    print(f"Saved: {svg_path}")


def main():
    results = load_results()

    expected_records = len(BUDGETS) * len(SEEDS) * len(CLASS_ORDER) * 2

    if len(results) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records; found {len(results)}"
        )

    print(f"Loaded {len(results)} per-class records.")

    for metric_name, config in METRICS.items():
        plot_metric(results, metric_name, config)


if __name__ == "__main__":
    main()