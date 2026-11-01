"""Check PyTorch CUDA availability and run a small GPU smoke test."""

from __future__ import annotations

import argparse
import platform
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--min-vram-gb", type=float, default=6.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
    except ImportError as error:
        raise SystemExit(
            "PyTorch is not installed. Follow GPU_HANDOFF.md before running this check."
        ) from error

    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        if args.require_cuda:
            raise SystemExit("CUDA is required but not available")
        print("No CUDA device detected; the smoke test was skipped.")
        return

    device_count = torch.cuda.device_count()
    print(f"CUDA device count: {device_count}")
    for index in range(device_count):
        properties = torch.cuda.get_device_properties(index)
        vram_gb = properties.total_memory / 1024**3
        print(
            f"GPU {index}: {properties.name}, "
            f"{vram_gb:.2f} GiB VRAM, "
            f"compute capability {properties.major}.{properties.minor}"
        )

    primary_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / 1024**3
    )
    if primary_vram_gb < args.min_vram_gb:
        raise SystemExit(
            f"GPU 0 has {primary_vram_gb:.2f} GiB VRAM, below the "
            f"{args.min_vram_gb:.2f} GiB requirement"
        )

    left = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
    right = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
    result = left @ right
    torch.cuda.synchronize()
    print(
        "FP16 matrix multiply: OK "
        f"(checksum={result.float().mean().item():.6f})"
    )


if __name__ == "__main__":
    main()
