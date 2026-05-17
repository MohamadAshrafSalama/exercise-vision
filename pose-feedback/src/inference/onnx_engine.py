"""
ONNX Runtime inference engine for form-error classification.

Loads an exported ONNX model and runs inference with automatic fallback
to CPU when GPU providers are unavailable.  Designed for low-latency
real-time use at 30+ FPS.
"""

import numpy as np
import onnxruntime as ort


class ONNXEngine:
    """Thin wrapper around ONNX Runtime for form-error prediction."""

    def __init__(self, model_path, use_gpu=True):
        providers = self._select_providers(use_gpu)
        self.session = ort.InferenceSession(model_path, providers=providers)

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        meta = self.session.get_inputs()[0]
        self.input_shape = meta.shape  # e.g. ['batch_size', 60, 48]
        print(f"Loaded ONNX model from {model_path}")
        print(f"  Provider: {self.session.get_providers()[0]}")
        print(f"  Input shape: {self.input_shape}")

    def _select_providers(self, use_gpu):
        available = ort.get_available_providers()
        if use_gpu and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_gpu and "CoreMLExecutionProvider" in available:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def predict(self, features):
        """Run inference on a single sample.

        Parameters
        ----------
        features : np.ndarray
            Shape (T, D) or (1, T, D).

        Returns
        -------
        probs : np.ndarray
            Shape (C,) — sigmoid probabilities for each error class.
        """
        if features.ndim == 2:
            features = features[np.newaxis, :]

        features = features.astype(np.float32)
        logits = self.session.run(
            [self.output_name],
            {self.input_name: features},
        )[0]

        probs = self._sigmoid(logits[0])
        return probs

    def predict_batch(self, batch):
        """Run inference on a batch.

        Parameters
        ----------
        batch : np.ndarray
            Shape (B, T, D).

        Returns
        -------
        probs : np.ndarray
            Shape (B, C).
        """
        batch = batch.astype(np.float32)
        logits = self.session.run(
            [self.output_name],
            {self.input_name: batch},
        )[0]
        return self._sigmoid(logits)

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))
