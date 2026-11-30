import time
import statistics
from pathlib import Path

import torch

from models.easegnet import EASegNet


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINTS = {
    "Supervised": ROOT / "checkpoints/supervised/easegnet_seed0_10pct_best.pth",
    "Mean Teacher Student": ROOT / "checkpoints/mean_teacher/easegnet_mean_teacher_seed0_10pct_best.pth",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WARMUP = 50
NUM_RUNS = 200
INPUT_SHAPE = (1, 3, 360, 480)


def load_model(method, checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    model = EASegNet(num_classes=11, pretrained=False)

    if method == "Supervised":
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint["student_state_dict"]

    model.load_state_dict(state, strict=True)
    model.to(DEVICE)
    model.eval()

    return model, checkpoint


def benchmark(method, checkpoint_path):
    model, checkpoint = load_model(method, checkpoint_path)

    dummy_input = torch.randn(INPUT_SHAPE, device=DEVICE)

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Warm-up
    with torch.inference_mode():
        for _ in range(NUM_WARMUP):
            _ = model(dummy_input)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    # Timed inference
    latencies = []

    with torch.inference_mode():
        for _ in range(NUM_RUNS):
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(dummy_input)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()
            latencies.append((end - start) * 1000)

    latencies.sort()

    mean_latency = statistics.mean(latencies)
    median_latency = statistics.median(latencies)
    p95_latency = latencies[int(0.95 * (len(latencies) - 1))]
    fps = 1000 / mean_latency

    parameters = sum(p.numel() for p in model.parameters())
    model_size_mb = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    ) / (1024 ** 2)

    checkpoint_size_mb = Path(checkpoint_path).stat().st_size / (1024 ** 2)

    peak_memory_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if DEVICE.type == "cuda"
        else None
    )

    print(f"\n--- {method} ---")
    print(f"Parameters:          {parameters:,}")
    print(f"Model weights:       {model_size_mb:.2f} MB")
    print(f"Full checkpoint:     {checkpoint_size_mb:.2f} MB")
    print(f"Mean latency:        {mean_latency:.2f} ms")
    print(f"Median latency:      {median_latency:.2f} ms")
    print(f"P95 latency:         {p95_latency:.2f} ms")
    print(f"Throughput:          {fps:.2f} images/sec")
    print(f"Peak GPU memory:     {peak_memory_mb:.2f} MB" if peak_memory_mb is not None else "Peak GPU memory: N/A")

    del model, dummy_input
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Input resolution: {INPUT_SHAPE[3]} x {INPUT_SHAPE[2]}")
    print(f"Warm-up runs: {NUM_WARMUP}; measured runs: {NUM_RUNS}")

    for method, path in CHECKPOINTS.items():
        if not path.exists():
            raise FileNotFoundError(path)
        benchmark(method, path)