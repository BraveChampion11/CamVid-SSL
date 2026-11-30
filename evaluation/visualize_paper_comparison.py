import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from datasets.camvid_dataset import CamVidDataset
from datasets.camvid_classes import load_class_mapping, IGNORE_INDEX
from models.easegnet import EASegNet


IMAGE_SIZE = (480, 360)


def load_model(checkpoint_path, method, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model = EASegNet(num_classes=11, pretrained=False)

    if method == "supervised":
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint["student_state_dict"]

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    return model


def create_palette(color_to_id):
    """Create class-ID to RGB-colour mapping."""
    palette = {
        class_id: tuple(color)
        for color, class_id in color_to_id.items()
        if class_id != IGNORE_INDEX
    }
    palette[IGNORE_INDEX] = (0, 0, 0)
    return palette


def colorize_mask(mask, palette):
    """Convert a class-index mask into an RGB image."""
    mask = np.asarray(mask)
    height, width = mask.shape

    rgb = np.zeros((height, width, 3), dtype=np.uint8)

    for class_id, color in palette.items():
        rgb[mask == class_id] = color

    return rgb


def find_test_sample(dataset, image_name):
    """Find the requested image in the test dataset."""
    target_name = Path(image_name).name

    for index in range(len(dataset)):
        image_tensor, mask_tensor, filename = dataset[index]

        if Path(str(filename)).name == target_name:
            return image_tensor, mask_tensor, filename

    raise FileNotFoundError(
        f"{target_name} was not found in the test dataset."
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="0001TP_008550.png"
    )

    parser.add_argument(
        "--budget",
        type=int,
        choices=[10, 20, 30],
        default=30
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=[0, 1, 2],
        default=0
    )

    parser.add_argument(
        "--output",
        default="evaluation/visualizations/paper_comparisons"
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Load class mapping and colour palette.
    class_to_id, color_to_id = load_class_mapping()
    palette = create_palette(color_to_id)

    id_to_name = {
        class_id: class_name
        for class_name, class_id in class_to_id.items()
    }

    # Load test dataset without augmentation.
    dataset = CamVidDataset(
        split="test",
        manifest=None,
        image_size=IMAGE_SIZE,
        augment=False
    )

    image_tensor, mask_tensor, filename = find_test_sample(
        dataset, args.image
    )

    print("Selected test image:", filename)

    # Load original image.
    image_path = ROOT / "data" / "CamVid" / "test" / Path(args.image).name

    original = Image.open(image_path).convert("RGB")
    original = original.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

    # Ground truth is already resized with nearest-neighbour interpolation.
    ground_truth = mask_tensor.numpy().astype(np.uint8)

    # Checkpoint paths.
    supervised_path = (
        ROOT / "checkpoints" / "supervised" /
        f"easegnet_seed{args.seed}_{args.budget}pct_best.pth"
    )

    teacher_path = (
        ROOT / "checkpoints" / "mean_teacher" /
        f"easegnet_mean_teacher_seed{args.seed}_{args.budget}pct_best.pth"
    )

    if not supervised_path.exists():
        raise FileNotFoundError(supervised_path)

    if not teacher_path.exists():
        raise FileNotFoundError(teacher_path)

    # Load both models.
    supervised_model = load_model(
        supervised_path, "supervised", device
    )

    teacher_model = load_model(
        teacher_path, "mean_teacher", device
    )

    input_tensor = image_tensor.unsqueeze(0).to(device)

    # Generate predictions.
    with torch.inference_mode():
        supervised_logits = supervised_model(input_tensor)
        teacher_logits = teacher_model(input_tensor)

        supervised_prediction = (
            supervised_logits.argmax(dim=1)[0].cpu().numpy()
        )

        teacher_prediction = (
            teacher_logits.argmax(dim=1)[0].cpu().numpy()
        )

    # Convert masks to RGB.
    gt_rgb = colorize_mask(ground_truth, palette)
    supervised_rgb = colorize_mask(supervised_prediction, palette)
    teacher_rgb = colorize_mask(teacher_prediction, palette)

    # Four-panel comparison.
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))

    panels = [
        ("Original Image", np.asarray(original)),
        ("Ground Truth", gt_rgb),
        ("Supervised EASegNet", supervised_rgb),
        ("Mean Teacher EASegNet", teacher_rgb)
    ]

    for ax, (title, image) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"CamVid Test Comparison | {args.budget}% Labels | "
        f"Seed {args.seed} | {Path(filename).name}",
        fontsize=14,
        fontweight="bold"
    )

    # Shared class legend.
    legend_handles = [
        Patch(
            facecolor=np.array(palette[class_id]) / 255.0,
            label=id_to_name[class_id]
        )
        for class_id in sorted(id_to_name)
    ]

    legend_handles.append(
        Patch(facecolor="black", label="Ignored / Void")
    )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        fontsize=9,
        frameon=False
    )

    plt.tight_layout(rect=[0, 0.13, 1, 0.92])

    # Save outputs.
    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    filename_stem = Path(filename).stem
    output_name = (
        f"{filename_stem}_{args.budget}pct_seed{args.seed}"
    )

    png_path = output_dir / f"{output_name}.png"
    pdf_path = output_dir / f"{output_name}.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    plt.close(fig)

    print("\nComparison generated successfully.")
    print("PNG:", png_path)
    print("PDF:", pdf_path)


if __name__ == "__main__":
    main()