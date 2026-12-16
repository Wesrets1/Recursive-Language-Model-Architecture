"""Phase 4: export fine and coarse models to ONNX with a fixed-shape signature.

Usage:
    python export\\to_onnx.py --fine-checkpoint checkpoints\\fine --coarse-checkpoint checkpoints\\coarse --out-dir export\\onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def export_one(checkpoint: str, out_path: Path, seq_len: int = 64) -> None:
    from transformers import LlamaForCausalLM

    model = LlamaForCausalLM.from_pretrained(checkpoint).eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randint(0, model.config.vocab_size, (1, seq_len), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy,),
        str(out_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"exported {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fine-checkpoint", default="checkpoints/fine")
    p.add_argument("--coarse-checkpoint", default="checkpoints/coarse")
    p.add_argument("--out-dir", default="export/onnx")
    p.add_argument("--seq-len", type=int, default=64)
    args = p.parse_args()
    out = Path(args.out_dir)
    export_one(args.fine_checkpoint, out / "fine.onnx", args.seq_len)
    export_one(args.coarse_checkpoint, out / "coarse.onnx", args.seq_len)


if __name__ == "__main__":
    main()
