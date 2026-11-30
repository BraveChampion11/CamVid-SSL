from pathlib import Path
import torch
from torch.utils.data import DataLoader

from datasets.camvid_dataset import CamVidDataset
from models.easegnet import EASegNet

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_ID = 7
IGNORE_INDEX = 255


def main():
    dataset = CamVidDataset(
        split="test",
        manifest=None,
        image_size=(480, 360),
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    checkpoints = [
    ("Supervised", 30, 2, ROOT / "checkpoints/supervised/easegnet_seed2_30pct_best.pth"),
    ("Mean Teacher", 30, 2, ROOT / "checkpoints/mean_teacher/easegnet_mean_teacher_seed2_30pct_best.pth"),
]

    # Count ground-truth SignSymbol pixels once.
    gt_count = 0

    for _, masks, *_ in loader:
        valid = masks != IGNORE_INDEX
        gt_count += ((masks == CLASS_ID) & valid).sum().item()

    print(f"Test images: {len(dataset)}")
    print(f"Ground-truth SignSymbol pixels: {gt_count:,}")
    print("\nMethod        Budget  Seed  Predicted pixels  Intersection  IoU")

    for method, budget, seed, path in checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        model = EASegNet(num_classes=11, pretrained=False)

        if method == "Supervised":
            state = checkpoint["model_state_dict"]
        else:
            state = checkpoint["student_state_dict"]

        model.load_state_dict(state, strict=True)
        model.to(DEVICE).eval()

        pred_count = 0
        intersection = 0

        with torch.inference_mode():
            for images, masks, *_ in loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                predictions = model(images).argmax(dim=1)
                valid = masks != IGNORE_INDEX

                pred_class = (predictions == CLASS_ID) & valid
                gt_class = (masks == CLASS_ID) & valid

                pred_count += pred_class.sum().item()
                intersection += (pred_class & gt_class).sum().item()

        union = gt_count + pred_count - intersection
        iou = intersection / union if union else float("nan")

        print(
            f"{method:<14} {budget:>3}%   {seed}   "
            f"{pred_count:>15,}  {intersection:>12,}  {iou:.6f}"
        )

        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()