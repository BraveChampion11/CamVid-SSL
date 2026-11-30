import csv
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from models.easegnet import EASegNet
from datasets.camvid_dataset import CamVidDataset


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "evaluation" / "visualizations" / "predictions"

CLASS_CSV = ROOT / "data" / "CamVid" / "class_dict.csv"

IMAGE_SIZE = (480, 360)

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Class names and RGB palette
# --------------------------------------------------

def load_class_information():

    class_names = []
    palette = []

    with open(CLASS_CSV, newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:

            if int(row["class_11"]) == 1:

                class_names.append(row["name"].strip())

                palette.append([
                    int(row["r"]),
                    int(row["g"]),
                    int(row["b"])
                ])

    if len(class_names) != 11:
        raise ValueError("Expected exactly 11 classes.")

    return class_names, np.array(palette, dtype=np.uint8)


def colorize(mask, palette):

    mask = np.asarray(mask)
    height, width = mask.shape

    colored = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    valid = (mask >= 0) & (mask < len(palette))

    colored[valid] = palette[mask[valid]]

    # Ignore/unknown pixels shown in magenta
    colored[~valid] = [255, 0, 255]

    return colored


# --------------------------------------------------
# Image preprocessing reversal
# --------------------------------------------------

def denormalize(image_tensor):

    image = image_tensor.cpu().numpy().transpose(1, 2, 0)

    image = image * STD + MEAN

    return np.clip(image, 0, 1)


# --------------------------------------------------
# Load model checkpoint
# --------------------------------------------------

def load_model(checkpoint_path, method):

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    if method == "Supervised":
        state_dict = checkpoint["model_state_dict"]

    elif method == "Mean Teacher":
        state_dict = checkpoint["student_state_dict"]

    else:
        raise ValueError(f"Unknown method: {method}")

    model = EASegNet(
        num_classes=11,
        pretrained=False
    )

    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# Predict segmentation masks
# --------------------------------------------------

@torch.inference_mode()
def predict(model, image_tensor):

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    logits = model(image_tensor)

    prediction = torch.argmax(
        logits,
        dim=1
    )

    return prediction.squeeze(0).cpu().numpy()


# --------------------------------------------------
# Generate comparison figure
# --------------------------------------------------

def create_comparison(
    image,
    ground_truth,
    predictions,
    image_name,
    budget,
    class_names,
    palette
):

    fig, axes = plt.subplots(
        1, 8,
        figsize=(32, 6)
    )

    panels = [
        ("Original", image),
        (
            "Ground Truth",
            colorize(ground_truth, palette)
        ),
        (
            "Supervised S0",
            colorize(predictions["Supervised"][0], palette)
        ),
        (
            "Supervised S1",
            colorize(predictions["Supervised"][1], palette)
        ),
        (
            "Supervised S2",
            colorize(predictions["Supervised"][2], palette)
        ),
        (
            "Mean Teacher S0",
            colorize(predictions["Mean Teacher"][0], palette)
        ),
        (
            "Mean Teacher S1",
            colorize(predictions["Mean Teacher"][1], palette)
        ),
        (
            "Mean Teacher S2",
            colorize(predictions["Mean Teacher"][2], palette)
        )
    ]

    for axis, (title, content) in zip(axes, panels):

        axis.imshow(content)
        axis.set_title(title, fontsize=10)
        axis.axis("off")

    fig.suptitle(
        f"{image_name} | {budget}% Annotation Budget",
        fontsize=14
    )

    # Class legend
    legend_handles = []

    for class_id, class_name in enumerate(class_names):

        color = palette[class_id] / 255.0

        legend_handles.append(
            plt.Line2D(
                [0], [0],
                marker="s",
                color="w",
                markerfacecolor=color,
                markersize=8,
                label=class_name
            )
        )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.08)
    )

    plt.tight_layout(rect=[0, 0.12, 1, 0.92])

    output_path = (
        OUTPUT_DIR
        / f"{budget}pct"
        / f"{Path(image_name).stem}_comparison.png"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--budgets",
        nargs="+",
        type=int,
        default=[10, 20, 30]
    )

    parser.add_argument(
        "--num-images",
        type=int,
        default=6
    )

    args = parser.parse_args()

    if any(b not in (10, 20, 30) for b in args.budgets):
        raise ValueError("Budgets must be 10, 20 or 30.")

    if args.num_images < 1:
        raise ValueError("--num-images must be positive.")

    print("Device:", DEVICE)

    class_names, palette = load_class_information()

    dataset = CamVidDataset(
        split="test",
        manifest=None,
        image_size=IMAGE_SIZE,
        augment=False
    )

    # Select evenly spaced test images.
    indices = np.linspace(
        0,
        len(dataset) - 1,
        min(args.num_images, len(dataset)),
        dtype=int
    )

    selected_samples = []

    for index in indices:

        image_tensor, mask_tensor, image_name = dataset[index]

        selected_samples.append({
            "image_tensor": image_tensor,
            "mask": mask_tensor.numpy(),
            "image": denormalize(image_tensor),
            "name": image_name
        })

    # Cache predictions for each budget and method.
    for budget in args.budgets:

        print(f"\nProcessing {budget}% annotation budget...")

        predictions = {
            "Supervised": {},
            "Mean Teacher": {}
        }

        for method, directory, prefix, state_key in [
            (
                "Supervised",
                "supervised",
                "easegnet",
                "model_state_dict"
            ),
            (
                "Mean Teacher",
                "mean_teacher",
                "easegnet_mean_teacher",
                "student_state_dict"
            )
        ]:

            for seed in range(3):

                filename = (
                    f"{prefix}_seed{seed}_{budget}pct_best.pth"
                )

                checkpoint_path = (
                    CHECKPOINT_DIR / directory / filename
                )

                print(f"Loading {method}, seed {seed}...")

                model = load_model(
                    checkpoint_path,
                    method
                )

                for sample_index, sample in enumerate(selected_samples):

                    prediction = predict(
                        model,
                        sample["image_tensor"]
                    )

                    predictions[method].setdefault(
                        sample_index,
                        {}
                    )

                    predictions[method][sample_index][seed] = prediction

                del model

                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

        # Generate one comparison panel per image.
        for sample_index, sample in enumerate(selected_samples):

            sample_predictions = {
                "Supervised": predictions["Supervised"][sample_index],
                "Mean Teacher": predictions["Mean Teacher"][sample_index]
            }

            create_comparison(
                image=sample["image"],
                ground_truth=sample["mask"],
                predictions=sample_predictions,
                image_name=sample["name"],
                budget=budget,
                class_names=class_names,
                palette=palette
            )

    print("\nAll prediction comparisons generated successfully.")


if __name__ == "__main__":
    main()