"""
Real-time streaming inference pipeline.

Reads frames from a webcam or video source, runs pose detection,
extracts features over a sliding window, and classifies form errors
at 30 FPS with visual overlay feedback.
"""

import time
import cv2
import numpy as np
import yaml

from ..pose.detector import PoseDetector
from ..pose.keypoint_processor import KeypointProcessor
from .onnx_engine import ONNXEngine
from ..feedback.overlay import OverlayRenderer
from ..feedback.error_tracker import ErrorTracker


class StreamProcessor:
    """End-to-end streaming pipeline: capture -> detect -> classify -> render."""

    def __init__(self, config_path, model_path):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.detector = PoseDetector(
            min_detection_confidence=self.config.get("detection_confidence", 0.5),
            min_tracking_confidence=self.config.get("tracking_confidence", 0.5),
        )
        self.processor = KeypointProcessor(
            window_size=self.config.get("smoothing_window", 5),
        )
        self.engine = ONNXEngine(model_path)
        self.overlay = OverlayRenderer(self.config)
        self.tracker = ErrorTracker(
            error_classes=self.config["error_classes"],
            rep_angle_joint=tuple(self.config.get("rep_joint", [7, 9, 11])),
            rep_angle_range=self.config.get("rep_angle_range", [40, 160]),
        )

        self.window_size = self.config.get("window_size", 60)
        self.joint_triplets = [
            tuple(t) for t in self.config["joint_triplets"]
        ]
        self._feature_buffer = []

    def run(self, source=0):
        """Main loop. source is camera index or video file path."""
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        fps_timer = time.time()
        frame_count = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                keypoints = self.detector.detect(frame)
                errors = {}

                if keypoints is not None:
                    smoothed = self.processor.update(keypoints)
                    features = self.processor.extract_features(
                        smoothed, self.joint_triplets
                    )
                    self._feature_buffer.append(features)

                    if len(self._feature_buffer) > self.window_size:
                        self._feature_buffer = self._feature_buffer[-self.window_size:]

                    if len(self._feature_buffer) == self.window_size:
                        window = np.array(self._feature_buffer, dtype=np.float32)
                        probs = self.engine.predict(window)
                        errors = self._decode_errors(probs)
                        self.tracker.update(smoothed, errors)

                    angles = self.processor.compute_joint_angles(
                        smoothed, self.joint_triplets
                    )
                    frame = self.overlay.draw(frame, smoothed, errors, angles,
                                              self.tracker.stats)

                # FPS counter
                frame_count += 1
                elapsed = time.time() - fps_timer
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_timer = time.time()
                    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow("V-Coach", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.detector.close()

    def _decode_errors(self, probs, threshold=0.5):
        """Convert probability vector to dict of detected errors."""
        error_classes = self.config["error_classes"]
        errors = {}
        for i, name in enumerate(error_classes):
            if probs[i] > threshold:
                errors[name] = float(probs[i])
        return errors
