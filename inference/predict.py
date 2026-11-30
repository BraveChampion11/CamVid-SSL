from pathlib import Path
import argparse
import os

import numpy as np
import torch
from PIL import Image

# Project paths
ROOT = Path(__file__).resolve().parents[1]

import sys
sys.path.insert(0, str(ROOT))

from models.easegnet import EASegNet
from datasets.camvid_classes import load_class_mapping


# Training configuration
IMAGE_SIZE = (480, 360)

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


def preprocess_image(image):
    """
    Apply the same preprocessing used during training.
    """

    original_size = image.size

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    image_array = (image_array - MEAN) / STD

    image_tensor = torch.from_numpy(
        image_array.transpose(2, 0, 1).copy()
    ).float()

    return image_tensor.unsqueeze(0), original_size


def create_color_mask(prediction, class_to_id, color_to_id):
    """
    Convert class-index predictions into an RGB colour mask.
    """

    height, width = prediction.shape

    color_mask = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    # Build class ID -> RGB colour mapping
    id_to_color = {}

    for color, class_id in color_to_id.items():
        if class_id != 255:
            id_to_color[class_id] = color

    for class_id in range(len(class_to_id)):
        color = id_to_color[class_id]

        color_mask[prediction == class_id] = color

    return color_mask


def load_model(checkpoint_path, device):
    """
    Load EASegNet and trained checkpoint weights.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model = EASegNet(
        num_classes=11,
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(device)
    model.eval()

    print("Model loaded successfully.")
    print("Checkpoint:", checkpoint_path)
    print("Best validation mIoU:", checkpoint.get("best_mIoU"))

    return model


def predict(
    image_path,
    checkpoint_path,
    output_dir,
    device
):
    """
    Generate and save semantic segmentation predictions.
    """

    # Ensure relative class CSV path resolves correctly
    os.chdir(ROOT)

    class_to_id, color_to_id = load_class_mapping()

    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load input image
    image = Image.open(image_path).convert("RGB")

    # Preprocess
    input_tensor, original_size = preprocess_image(image)

    input_tensor = input_tensor.to(device)

    # Load trained model
    model = load_model(checkpoint_path, device)

    # Inference
    with torch.inference_mode():
        logits = model(input_tensor)
        print("Input:", input_tensor.shape)
        print("Raw logits:", logits.shape)

        prediction = torch.argmax(
            logits,
            dim=1
        )

    prediction = prediction.squeeze(0).cpu().numpy().astype(np.uint8)

    # Convert predictions to PIL mask
    class_mask = Image.fromarray(
        prediction,
        mode="L"
    )

    # Restore original image dimensions
    class_mask = class_mask.resize(
        original_size,
        Image.Resampling.NEAREST
    )

    prediction = np.asarray(class_mask)

    # Save raw class-index mask
    class_output = output_dir / f"{image_path.stem}_class_ids.png"

    class_mask.save(class_output)

    # Generate colourized mask
    color_prediction = create_color_mask(
        prediction,
        class_to_id,
        color_to_id
    )

    color_output = output_dir / f"{image_path.stem}_segmentation.png"

    Image.fromarray(color_prediction).save(color_output)

    # Report predicted classes
    print("\nPrediction completed.")
    print("Input image:", image_path)
    print("Class-index mask:", class_output)
    print("Colour segmentation:", color_output)

    print("\nDetected classes:")

    for class_name, class_id in class_to_id.items():
        if np.any(prediction == class_id):
            print(f"- {class_name}")


def main():

    parser = argparse.ArgumentParser(
        description="EASegNet CamVid inference"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/supervised/easegnet_seed0_30pct_best.pth"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="inference/predictions"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"]
    )

    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    print("Using device:", device)

    predict(
        image_path=args.image,
        checkpoint_path=args.checkpoint,
        output_dir=args.output,
        device=device
    )


if __name__ == "__main__":
    main()