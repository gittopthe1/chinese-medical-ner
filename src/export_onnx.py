"""Export trained SpanModel to ONNX and INT8 quantized ONNX for fast CPU deployment."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import load_model


class OnnxSpanWrapper:
    """Stateless ONNX Runtime session wrapper compatible with pipeline.merge_predictions()."""

    def __init__(self, onnx_path: str | Path, num_threads: int = 4) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(num_threads))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        self.path = str(onnx_path)

    def eval(self) -> OnnxSpanWrapper:
        return self

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.session.run(
            ["logits"],
            {
                "input_ids": input_ids.detach().cpu().numpy().astype(np.int64),
                "attention_mask": attention_mask.detach().cpu().numpy().astype(np.int64),
                "offsets": offsets.detach().cpu().numpy().astype(np.int64),
            },
        )
        return torch.from_numpy(outputs[0])


def _dynamo_export_supported() -> bool:
    """True on torch versions whose onnx.export accepts the dynamo kwarg (>=2.6)."""
    import inspect

    return "dynamo" in inspect.signature(torch.onnx.export).parameters


def export_model(
    model_dir: str | Path,
    quantize: bool = True,
    opset: int | None = None,
) -> dict[str, Any]:
    if opset is None:
        # torch>=2.6 defaults to the dynamo exporter, which emits opset>=18
        # constructs (e.g. Split num_outputs) and needs a matching declared
        # opset; torch 2.1's legacy exporter tops out at opset 17.
        opset = 20 if _dynamo_export_supported() else 17
    export_extra: dict[str, Any] = {}
    if opset < 18 and _dynamo_export_supported():
        # The dynamo path would emit nodes beyond the declared opset and
        # onnxruntime would reject the graph — use the legacy exporter instead.
        export_extra["dynamo"] = False
    root = Path(model_dir)
    model = load_model(root, torch.device("cpu"))
    model.eval()

    dummy_ids = torch.ones((1, 32), dtype=torch.long)
    dummy_mask = torch.ones((1, 32), dtype=torch.long)
    dummy_offsets = torch.stack(
        [torch.arange(0, 32, dtype=torch.long), torch.arange(1, 33, dtype=torch.long)],
        dim=-1,
    ).unsqueeze(0)

    onnx_path = root / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_ids, dummy_mask, dummy_offsets),
            str(onnx_path),
            input_names=["input_ids", "attention_mask", "offsets"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "offsets": {0: "batch", 1: "seq"},
                "logits": {0: "batch", 2: "seq", 3: "seq"},
            },
            opset_version=opset,
            do_constant_folding=True,
            **export_extra,
        )

    wrapper = OnnxSpanWrapper(onnx_path)
    with torch.no_grad():
        pt_out = model(dummy_ids, dummy_mask, dummy_offsets).numpy()
    ort_out = wrapper(dummy_ids, dummy_mask, dummy_offsets).numpy()
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    quant_path = None
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quant_path = root / "model.int8.onnx"
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(quant_path),
            weight_type=QuantType.QInt8,
        )

    return {
        "onnx_path": str(onnx_path),
        "quantized_path": str(quant_path) if quant_path else None,
        "fp32_max_abs_diff": max_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SpanModel checkpoint to ONNX / INT8")
    parser.add_argument("--model-dir", default="outputs/best")
    parser.add_argument("--no-quantize", action="store_true")
    parser.add_argument(
        "--opset",
        type=int,
        default=None,
        help="ONNX opset (default: 20 on torch>=2.6, 17 on older torch)",
    )
    args = parser.parse_args()
    info = export_model(args.model_dir, quantize=not args.no_quantize, opset=args.opset)
    print(f"ONNX export completed: {info}")


if __name__ == "__main__":
    main()
