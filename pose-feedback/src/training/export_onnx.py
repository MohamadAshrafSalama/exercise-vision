"""
Export a trained PyTorch form-error classifier to ONNX format.

The exported model accepts a (1, T, D) tensor and produces (1, C) logits
where C is the number of error classes.  Designed for deployment with
ONNX Runtime on CPU or edge devices.
"""

import argparse
import torch
import numpy as np

from .trainer import build_model


def export_to_onnx(checkpoint_path, output_path, arch="lstm",
                   input_dim=48, num_classes=15, window_size=60):
    """Load a checkpoint and export to ONNX.

    Parameters
    ----------
    checkpoint_path : str
        Path to the .pt state dict.
    output_path : str
        Where to write the .onnx file.
    arch : str
        Model architecture ("lstm" or "conv1d").
    input_dim : int
        Feature dimension per timestep.
    num_classes : int
        Number of error classes.
    window_size : int
        Temporal window length.
    """
    model = build_model(arch, input_dim, num_classes)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.randn(1, window_size, input_dim)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )
    print(f"Exported ONNX model to {output_path}")

    # Verify exported model
    _verify_onnx(output_path, dummy_input, model)


def _verify_onnx(onnx_path, dummy_input, torch_model):
    """Verify ONNX output matches PyTorch output."""
    import onnxruntime as ort

    session = ort.InferenceSession(onnx_path)
    ort_inputs = {"features": dummy_input.numpy()}
    ort_outputs = session.run(None, ort_inputs)[0]

    with torch.no_grad():
        torch_outputs = torch_model(dummy_input).numpy()

    diff = np.abs(ort_outputs - torch_outputs).max()
    print(f"Max absolute difference: {diff:.6f}")
    assert diff < 1e-4, f"ONNX verification failed, diff={diff}"
    print("ONNX verification passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arch", default="lstm", choices=["lstm", "conv1d"])
    parser.add_argument("--input-dim", type=int, default=48)
    parser.add_argument("--num-classes", type=int, default=15)
    parser.add_argument("--window-size", type=int, default=60)
    args = parser.parse_args()

    export_to_onnx(args.checkpoint, args.output, args.arch,
                   args.input_dim, args.num_classes, args.window_size)
