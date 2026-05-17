"""
Batch video processing for offline form-error analysis.

Processes a directory of exercise videos, extracts pose features,
runs the classifier, and writes per-video JSON reports.
"""

import os
import json
import cv2
import numpy as np
from tqdm import tqdm

from ..pose.detector import PoseDetector
from ..pose.keypoint_processor import KeypointProcessor
from .onnx_engine import ONNXEngine


class BatchProcessor:
    """Offline batch processor for exercise video analysis."""

    def __init__(self, model_path, config, use_gpu=True):
        self.engine = ONNXEngine(model_path, use_gpu=use_gpu)
        self.config = config
        self.window_size = config.get("window_size", 60)
        self.joint_triplets = [tuple(t) for t in config["joint_triplets"]]
        self.error_classes = config["error_classes"]
        self.error_threshold = config.get("error_threshold", 0.5)

    def process_video(self, video_path):
        """Analyze a single video and return a results dict.

        Returns
        -------
        results : dict
            Keys: "video", "total_frames", "windows_analyzed",
            "errors_detected" (list of dicts with frame range and errors).
        """
        detector = PoseDetector(static_image_mode=False)
        processor = KeypointProcessor(
            window_size=self.config.get("smoothing_window", 5)
        )

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        feature_buffer = []
        all_errors = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            keypoints = detector.detect(frame)
            if keypoints is not None:
                smoothed = processor.update(keypoints)
                features = processor.extract_features(
                    smoothed, self.joint_triplets
                )
                feature_buffer.append(features)

                if len(feature_buffer) == self.window_size:
                    window = np.array(feature_buffer, dtype=np.float32)
                    probs = self.engine.predict(window)
                    errors = self._decode_errors(probs)
                    if errors:
                        all_errors.append({
                            "frame_start": frame_idx - self.window_size + 1,
                            "frame_end": frame_idx,
                            "errors": errors,
                        })
                    feature_buffer = feature_buffer[self.window_size // 2:]

            frame_idx += 1

        cap.release()
        detector.close()

        return {
            "video": os.path.basename(video_path),
            "total_frames": total_frames,
            "windows_analyzed": len(all_errors),
            "errors_detected": all_errors,
        }

    def process_directory(self, input_dir, output_dir):
        """Process all videos in a directory, write JSON reports."""
        os.makedirs(output_dir, exist_ok=True)
        video_extensions = {".mp4", ".avi", ".mov", ".mkv"}

        video_files = [
            f for f in os.listdir(input_dir)
            if os.path.splitext(f)[1].lower() in video_extensions
        ]

        results = []
        for video_file in tqdm(video_files, desc="Processing videos"):
            video_path = os.path.join(input_dir, video_file)
            result = self.process_video(video_path)
            results.append(result)

            report_name = os.path.splitext(video_file)[0] + "_report.json"
            report_path = os.path.join(output_dir, report_name)
            with open(report_path, "w") as f:
                json.dump(result, f, indent=2)

        # Write summary
        summary_path = os.path.join(output_dir, "batch_summary.json")
        summary = {
            "total_videos": len(results),
            "results": results,
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"Processed {len(results)} videos. Reports saved to {output_dir}")
        return results

    def _decode_errors(self, probs):
        errors = {}
        for i, name in enumerate(self.error_classes):
            if probs[i] > self.error_threshold:
                errors[name] = float(probs[i])
        return errors
