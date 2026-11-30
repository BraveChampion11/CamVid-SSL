import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch.utils.data import DataLoader

from datasets.camvid_dataset import CamVidDataset
from models.easegnet import EASegNet

# ============================================================
# CONFIGURATION
# ============================================================



NUM_CLASSES = 11
IGNORE_INDEX = 255
IMAGE_SIZE = (480, 360)

BUDGETS = [10, 20, 30]
SEEDS = [0, 1, 2]

CONFIDENCE_THRESHOLD = 0.70

# Qualitative examples use seed 0 consistently.
QUALITATIVE_SEED = 0
NUMBER_OF_IMAGES = 5

CLASS_NAMES = [
    "Bicyclist",
    "Building",
    "Car",
    "Column/Pole",
    "Fence",
    "Pedestrian",
    "Road",
    "Sidewalk",
    "SignSymbol",
    "Sky",
    "Tree",
]

# IMPORTANT:
# Verify this palette against your dataset's actual class-ID mapping.
# Pedestrian and SignSymbol currently share a color in the supplied palette.
CLASS_COLORS = np.array([
    [220, 20, 60],
    [70, 70, 70],
    [0, 0, 142],
    [153, 153, 153],
    [190, 153, 153],
    [220, 220, 0],
    [128, 64, 128],
    [244, 35, 232],
    [220, 220, 0],
    [70, 130, 180],
    [107, 142, 35],
], dtype=np.uint8)

OUTPUT_DIR = ROOT / "evaluation" / "paper_figures"


# ============================================================
# PATH HELPERS
# ============================================================

def get_csv_path(method, budget, seed):

    if method == "supervised":
        return (
            ROOT / "logs" / "supervised" /
            f"easegnet_seed{seed}_{budget}pct.csv"
        )

    return (
        ROOT / "logs" / "mean_teacher" /
        f"easegnet_mean_teacher_seed{seed}_{budget}pct.csv"
    )


def get_checkpoint_path(method, budget, seed):

    if method == "supervised":
        return (
            ROOT / "checkpoints" / "supervised" /
            f"easegnet_seed{seed}_{budget}pct_best.pth"
        )

    return (
        ROOT / "checkpoints" / "mean_teacher" /
        f"easegnet_mean_teacher_seed{seed}_{budget}pct_best.pth"
    )


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(checkpoint_path, method, device, model_role=None):

    model = EASegNet(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    if method == "supervised":
        state = checkpoint["model_state_dict"]

    elif method == "mean_teacher":

        if model_role == "teacher":
            state = checkpoint["teacher_state_dict"]

        elif model_role == "student":
            state = checkpoint["student_state_dict"]

        else:
            raise ValueError(
                "For Mean Teacher, model_role must be 'student' or 'teacher'."
            )

    else:
        raise ValueError(f"Unknown method: {method}")

    model.load_state_dict(state)
    model.eval()

    return model


# ============================================================
# DATASET
# ============================================================

def get_test_loader():

    dataset = CamVidDataset(
        split="test",
        manifest=None,
        image_size=IMAGE_SIZE,
        augment=False
    )

    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )


# ============================================================
# CSV LOADING AND VALIDATION
# ============================================================

def load_logs(method, budget):

    frames = []

    for seed in SEEDS:

        path = get_csv_path(method, budget, seed)

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        required = [
            "update",
            "validation_loss",
            "validation_pixel_accuracy",
        ]

        if method == "supervised":
            required.append("average_training_loss")
        else:
            required.extend([
                "average_training_total_loss",
                "average_unsupervised_loss",
                "average_pseudo_label_coverage",
            ])

        for column in required:
            if column not in df.columns:
                raise ValueError(
                    f"Missing '{column}' in {path}"
                )

        df["seed"] = seed
        frames.append(df)

    return frames


# ============================================================
# MEAN AND STANDARD DEVIATION PLOTTING
# ============================================================

def plot_mean_std(ax, frames, x_column, y_column, label,
                  color=None, linestyle="-"):

    aligned = []

    for df in frames:

        temp = df[["update", y_column]].dropna()
        temp = temp.groupby("update", as_index=False)[y_column].mean()
        temp = temp.set_index("update")

        aligned.append(temp[y_column].rename(str(len(aligned))))

    combined = pd.concat(aligned, axis=1)

    mean = combined.mean(axis=1)
    std = combined.std(axis=1, ddof=1).fillna(0)

    x = mean.index.to_numpy()
    y = mean.to_numpy()
    s = std.to_numpy()

    line, = ax.plot(
        x,
        y,
        label=label,
        color=color,
        linestyle=linestyle,
        linewidth=2
    )

    ax.fill_between(
        x,
        y - s,
        y + s,
        color=line.get_color(),
        alpha=0.15
    )


# ============================================================
# FIGURE 1: TRAINING AND VALIDATION CURVES
# ============================================================

def plot_training_curves(budget):

    supervised_frames = load_logs("supervised", budget)
    mt_frames = load_logs("mean_teacher", budget)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # ---------------- LOSS ----------------

    plot_mean_std(
        axes[0],
        supervised_frames,
        "update",
        "average_training_loss",
        "Supervised Training Loss"
    )

    plot_mean_std(
        axes[0],
        supervised_frames,
        "update",
        "validation_loss",
        "Supervised Validation Loss",
        linestyle="--"
    )

    plot_mean_std(
        axes[0],
        mt_frames,
        "update",
        "average_training_total_loss",
        "Mean Teacher Training Total Loss"
    )

    plot_mean_std(
        axes[0],
        mt_frames,
        "update",
        "validation_loss",
        "Mean Teacher Validation Loss",
        linestyle="--"
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Training Updates")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # ---------------- VALIDATION ACCURACY ----------------

    plot_mean_std(
        axes[1],
        supervised_frames,
        "update",
        "validation_pixel_accuracy",
        "Supervised"
    )

    plot_mean_std(
        axes[1],
        mt_frames,
        "update",
        "validation_pixel_accuracy",
        "Mean Teacher"
    )

    axes[1].set_title("Validation Pixel Accuracy")
    axes[1].set_xlabel("Training Updates")
    axes[1].set_ylabel("Pixel Accuracy (%)")

    # CSV accuracy is stored as a fraction.
    axes[1].set_ylim(0, 100)

    # Convert plotted values to percentage.
    for line in axes[1].lines:
        line.set_ydata(line.get_ydata() * 100)

    # Update shaded regions too by plotting a separate percentage figure
    # is preferable; therefore use the percentage-scaled data directly
    # in the helper below for final accuracy rendering.
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    # Rebuild accuracy plot correctly in percentage units.
    axes[1].clear()

    for frames, label in [
        (supervised_frames, "Supervised"),
        (mt_frames, "Mean Teacher"),
    ]:

        aligned = []

        for df in frames:
            temp = df[["update", "validation_pixel_accuracy"]].dropna()
            temp = temp.groupby("update", as_index=False).mean()
            temp = temp.set_index("update")["validation_pixel_accuracy"]
            aligned.append(temp)

        combined = pd.concat(aligned, axis=1)
        mean = combined.mean(axis=1) * 100
        std = combined.std(axis=1, ddof=1).fillna(0) * 100

        axes[1].plot(
            mean.index,
            mean.values,
            linewidth=2,
            label=label
        )

        axes[1].fill_between(
            mean.index,
            mean.values - std.values,
            mean.values + std.values,
            alpha=0.15
        )

    axes[1].set_title("Validation Pixel Accuracy")
    axes[1].set_xlabel("Training Updates")
    axes[1].set_ylabel("Pixel Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle(
        f"EASegNet Learning Curves — {budget}% Labeled Data",
        fontsize=14
    )

    plt.tight_layout()

    path = OUTPUT_DIR / f"training_curves_{budget}pct.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


# ============================================================
# FIGURE 2: MEAN TEACHER DIAGNOSTICS
# ============================================================

def plot_mean_teacher_diagnostics(budget):

    frames = load_logs("mean_teacher", budget)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    plot_mean_std(
        axes[0],
        frames,
        "update",
        "average_unsupervised_loss",
        "Unsupervised Loss"
    )

    axes[0].set_title("Mean Teacher Unsupervised Loss")
    axes[0].set_xlabel("Training Updates")
    axes[0].set_ylabel("Unsupervised Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    plot_mean_std(
        axes[1],
        frames,
        "update",
        "average_pseudo_label_coverage",
        "Pseudo-label Coverage"
    )

    axes[1].set_title("Pseudo-label Coverage")
    axes[1].set_xlabel("Training Updates")
    axes[1].set_ylabel("Coverage (%)")
    axes[1].set_ylim(0, 100)

    # Convert fraction to percentage.
    for line in axes[1].lines:
        line.set_ydata(line.get_ydata() * 100)

    # Rebuild the coverage plot with percentage-scaled mean and std.
    axes[1].clear()

    aligned = []

    for df in frames:
        temp = df[["update", "average_pseudo_label_coverage"]].dropna()
        temp = temp.groupby("update", as_index=False).mean()
        temp = temp.set_index("update")["average_pseudo_label_coverage"]
        aligned.append(temp)

    combined = pd.concat(aligned, axis=1)

    mean = combined.mean(axis=1) * 100
    std = combined.std(axis=1, ddof=1).fillna(0) * 100

    axes[1].plot(
        mean.index,
        mean.values,
        linewidth=2,
        label="Mean Coverage"
    )

    axes[1].fill_between(
        mean.index,
        mean.values - std.values,
        mean.values + std.values,
        alpha=0.15
    )

    axes[1].set_title("Pseudo-label Coverage")
    axes[1].set_xlabel("Training Updates")
    axes[1].set_ylabel("Coverage (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle(
        f"Mean Teacher Training Diagnostics — {budget}% Budget",
        fontsize=14
    )

    plt.tight_layout()

    path = OUTPUT_DIR / f"mean_teacher_diagnostics_{budget}pct.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


# ============================================================
# CONFUSION MATRIX CALCULATION
# ============================================================

def calculate_confusion_matrix(model, loader, device):

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    model.eval()

    with torch.no_grad():

        for images, masks, _ in loader:

            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            predictions = logits.argmax(dim=1)

            valid = (
                (masks != IGNORE_INDEX) &
                (masks >= 0) &
                (masks < NUM_CLASSES) &
                (predictions >= 0) &
                (predictions < NUM_CLASSES)
            )

            y_true = masks[valid].cpu().numpy().astype(np.int64)
            y_pred = predictions[valid].cpu().numpy().astype(np.int64)

            encoded = NUM_CLASSES * y_true + y_pred

            confusion += np.bincount(
                encoded,
                minlength=NUM_CLASSES ** 2
            ).reshape(NUM_CLASSES, NUM_CLASSES)

    return confusion


# ============================================================
# FIGURE 3: PAIRED CONFUSION MATRICES
# ============================================================

def generate_confusion_matrices(budget, loader, device):

    sup_total = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    mt_total = np.zeros_like(sup_total)

    for seed in SEEDS:

        sup_path = get_checkpoint_path("supervised", budget, seed)
        mt_path = get_checkpoint_path("mean_teacher", budget, seed)

        sup_model = load_model(
            sup_path,
            "supervised",
            device
        )

        mt_model = load_model(
            mt_path,
            "mean_teacher",
            device,
            model_role="student"
        )

        sup_total += calculate_confusion_matrix(
            sup_model, loader, device
        )

        mt_total += calculate_confusion_matrix(
            mt_model, loader, device
        )

        del sup_model, mt_model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    matrices = [
        ("Supervised", sup_total),
        ("Mean Teacher", mt_total),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(22, 9))

    for ax, (title, confusion) in zip(axes, matrices):

        row_sums = confusion.sum(axis=1, keepdims=True)

        normalized = np.divide(
            confusion.astype(np.float64),
            row_sums,
            out=np.zeros_like(confusion, dtype=np.float64),
            where=row_sums != 0
        )

        sns.heatmap(
            normalized * 100,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            vmin=0,
            vmax=100,
            cbar_kws={"label": "Percentage (%)"},
            ax=ax
        )

        ax.set_title(title)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Ground-Truth Class")
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle(
        f"Confusion Matrices — {budget}% Labeled Data "
        f"(Aggregated Across 3 Seeds)",
        fontsize=15
    )

    plt.tight_layout()

    path = OUTPUT_DIR / f"confusion_matrices_{budget}pct.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")

    np.savetxt(
        OUTPUT_DIR / f"confusion_counts_supervised_{budget}pct.csv",
        sup_total,
        delimiter=",",
        fmt="%d"
    )

    np.savetxt(
        OUTPUT_DIR / f"confusion_counts_mean_teacher_{budget}pct.csv",
        mt_total,
        delimiter=",",
        fmt="%d"
    )


# ============================================================
# QUALITATIVE VISUALIZATION HELPERS
# ============================================================

def denormalize_image(image):

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    image = image.cpu() * std + mean
    image = image.clamp(0, 1)

    return (
        image.permute(1, 2, 0).numpy() * 255
    ).astype(np.uint8)


def colorize_mask(mask):

    mask = mask.astype(np.int64)

    output = np.zeros(
        (*mask.shape, 3),
        dtype=np.uint8
    )

    valid = (
        (mask >= 0) &
        (mask < NUM_CLASSES)
    )

    output[valid] = CLASS_COLORS[mask[valid]]
    output[~valid] = [0, 0, 0]

    return output


# ============================================================
# FIGURE 4: QUALITATIVE COMPARISON
# ============================================================

def generate_qualitative_comparison(
    budget,
    loader,
    device,
    number_of_images=NUMBER_OF_IMAGES
):

    seed = QUALITATIVE_SEED

    sup_model = load_model(
        get_checkpoint_path("supervised", budget, seed),
        "supervised",
        device
    )

    mt_student = load_model(
        get_checkpoint_path("mean_teacher", budget, seed),
        "mean_teacher",
        device,
        model_role="student"
    )

    mt_teacher = load_model(
        get_checkpoint_path("mean_teacher", budget, seed),
        "mean_teacher",
        device,
        model_role="teacher"
    )

    selected = 0

    with torch.no_grad():

        for images, masks, image_paths in loader:

            images = images.to(device)

            sup_logits = sup_model(images)
            student_logits = mt_student(images)
            teacher_logits = mt_teacher(images)

            sup_prediction = (
                sup_logits.argmax(dim=1)[0].cpu().numpy()
            )

            student_prediction = (
                student_logits.argmax(dim=1)[0].cpu().numpy()
            )

            teacher_probabilities = torch.softmax(
                teacher_logits,
                dim=1
            )

            teacher_confidence, teacher_prediction = (
                teacher_probabilities.max(dim=1)
            )

            teacher_prediction = (
                teacher_prediction[0].cpu().numpy()
            )

            teacher_confidence = (
                teacher_confidence[0].cpu().numpy()
            )

            # Apply the same confidence threshold used in training.
            teacher_prediction[
                teacher_confidence < CONFIDENCE_THRESHOLD
            ] = IGNORE_INDEX

            ground_truth = masks[0].cpu().numpy()
            original = denormalize_image(images[0])

            fig, axes = plt.subplots(
                1, 5,
                figsize=(23, 5)
            )

            panels = [
                (original, "Input Image"),
                (colorize_mask(ground_truth), "Ground Truth"),
                (colorize_mask(sup_prediction), "Supervised"),
                (colorize_mask(student_prediction), "Mean Teacher Student"),
                (colorize_mask(teacher_prediction), "EMA Teacher Pseudo-labels"),
            ]

            for ax, (image, title) in zip(axes, panels):

                ax.imshow(image)
                ax.set_title(title, fontsize=10)
                ax.axis("off")

            fig.suptitle(
                f"CamVid Test Comparison — {budget}% Budget, Seed {seed}",
                fontsize=13
            )

            plt.tight_layout()

            path = OUTPUT_DIR / (
                f"qualitative_{budget}pct_seed{seed}_{selected}.png"
            )

            plt.savefig(path, dpi=300, bbox_inches="tight")
            plt.close()

            print(f"Saved: {path}")

            selected += 1

            if selected >= number_of_images:
                break

    del sup_model, mt_student, mt_teacher

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Output directory:", OUTPUT_DIR)

    test_loader = get_test_loader()

    for budget in BUDGETS:

        print("\n" + "=" * 60)
        print(f"PROCESSING {budget}% LABELED DATA")
        print("=" * 60)

        # Figure 1: learning curves
        plot_training_curves(budget)

        # Figure 2: Mean Teacher diagnostics
        plot_mean_teacher_diagnostics(budget)

        # Figure 3: paired confusion matrices
        generate_confusion_matrices(
            budget,
            test_loader,
            device
        )

        # Figure 4: qualitative examples
        generate_qualitative_comparison(
            budget,
            test_loader,
            device
        )

    print("\nAll requested figures have been generated.")


if __name__ == "__main__":
    main()