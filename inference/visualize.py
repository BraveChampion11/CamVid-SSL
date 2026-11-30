from pathlib import Path
import argparse

import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def visualize_prediction(
    image_path: Path,
    mask_path: Path,
    output_path: Path,
    alpha: float = 0.45,
):
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    if not mask_path.exists():
        raise FileNotFoundError(f"Prediction mask not found: {mask_path}")

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Alpha must be between 0 and 1.")

    # Load original image and predicted colour segmentation.
    original = Image.open(image_path).convert("RGB")
    prediction = Image.open(mask_path).convert("RGB")

    # Ensure both images have identical dimensions.
    if prediction.size != original.size:
        prediction = prediction.resize(
            original.size,
            Image.Resampling.NEAREST
        )

    # Blend segmentation with original image.
    overlay = Image.blend(original, prediction, alpha)

    # Create output directory.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Generate visualization.
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(original)
    axes[0].set_title("Original Image")

    axes[1].imshow(prediction)
    axes[1].set_title("Predicted Segmentation")

    axes[2].imshow(overlay)
    axes[2].set_title(f"Segmentation Overlay (alpha={alpha})")

    for axis in axes:
        axis.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Visualization generated successfully.")
    print(f"Output: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize CamVid segmentation predictions."
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the original input image."
    )

    parser.add_argument(
        "--mask",
        default=None,
        help="Path to the predicted colour segmentation mask."
    )

    parser.add_argument(
        "--output",
        default="inference/visualizations",
        help="Directory for saving the visualization."
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="Overlay transparency between 0 and 1."
    )

    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = ROOT / image_path

    if args.mask:
        mask_path = Path(args.mask)
        if not mask_path.is_absolute():
            mask_path = ROOT / mask_path
    else:
        mask_path = (
            ROOT
            / "inference"
            / "predictions"
            / f"{image_path.stem}_segmentation.png"
        )

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    output_path = output_dir / f"{image_path.stem}_visualization.png"

    visualize_prediction(
        image_path=image_path,
        mask_path=mask_path,
        output_path=output_path,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()