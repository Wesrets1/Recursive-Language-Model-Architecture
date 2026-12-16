"""Verify the device switch (cpu / xpu / cuda / auto) works for a tiny forward pass."""

from __future__ import annotations

import argparse

import torch

from shared import get_device, print_runtime_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "xpu", "cuda"])
    args = parser.parse_args()

    print_runtime_info()
    for name in ["cpu", "xpu", "cuda"]:
        try:
            dev = get_device(name)
        except RuntimeError as exc:
            print(f"{name}: unavailable ({exc})")
            continue
        x = torch.randn(4, 4, device=dev)
        y = (x @ x).sum().item()
        print(f"{name}: OK, device={dev}, matmul sum={y:.4f}")
    print("selected:", get_device(args.device))


if __name__ == "__main__":
    main()
