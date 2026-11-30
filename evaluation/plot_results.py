import csv
from pathlib import Path

import matplotlib.pyplot as plt


# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RESULTS_FILE = ROOT / "evaluation" / "test_results" / "test_results_summary.csv"

OUTPUT_DIR = ROOT / "evaluation" / "visualizations" / "performance"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Read experimental results
# --------------------------------------------------

def load_results():
    with open(RESULTS_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        raise ValueError("No results found in the summary CSV.")

    return rows


# --------------------------------------------------
# Plot metric against annotation budget
# --------------------------------------------------

def plot_metric(rows, metric, title, ylabel, filename):

    budgets = [10, 20, 30]

    methods = {
        "Supervised": [],
        "Mean Teacher": []
    }

    for method in methods:

        for budget in budgets:

            matching = [
                row for row in rows
                if row["method"] == method
                and int(row["budget"]) == budget
            ]

            if len(matching) != 1:
                raise ValueError(
                    f"Expected one summary row for {method}, "
                    f"{budget}%, found {len(matching)}."
                )

            row = matching[0]

            mean = float(row[f"{metric}_mean"]) * 100
            std = float(row[f"{metric}_std"]) * 100

            methods[method].append((mean, std))

    plt.figure(figsize=(8, 5))

    for method, values in methods.items():

        means = [value[0] for value in values]
        stds = [value[1] for value in values]

        plt.errorbar(
            budgets,
            means,
            yerr=stds,
            marker="o",
            markersize=7,
            linewidth=2,
            capsize=5,
            label=method
        )

    plt.xticks(budgets, ["10%", "20%", "30%"])
    plt.xlabel("Labeled Training Data")
    plt.ylabel(ylabel)
    plt.title(title)

    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    output_path = OUTPUT_DIR / filename

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {output_path}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    rows = load_results()

    plots = [
        (
            "mIoU",
            "Test mIoU vs Annotation Budget",
            "Mean Intersection over Union (%)",
            "test_miou.png"
        ),
        (
            "Dice",
            "Test Dice Score vs Annotation Budget",
            "Dice Score (%)",
            "test_dice.png"
        ),
        (
            "Boundary_F1",
            "Test Boundary F1 vs Annotation Budget",
            "Boundary F1 Score (%)",
            "test_boundary_f1.png"
        ),
        (
            "pixel_accuracy",
            "Test Pixel Accuracy vs Annotation Budget",
            "Pixel Accuracy (%)",
            "test_pixel_accuracy.png"
        )
    ]

    for metric, title, ylabel, filename in plots:

        plot_metric(
            rows,
            metric,
            title,
            ylabel,
            filename
        )

    print("\nAll performance plots generated successfully.")


if __name__ == "__main__":
    main()