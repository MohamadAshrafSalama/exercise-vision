"""MediaPipe pose detection wrapper for real-time landmark extraction."""

import mediapipe as mp
import numpy as np


class PoseEstimator:
    """Wraps MediaPipe Pose for consistent landmark extraction."""

    LANDMARK_NAMES = {
        0: "nose", 11: "left_shoulder", 12: "right_shoulder",
        13: "left_elbow", 14: "right_elbow", 15: "left_wrist",
        16: "right_wrist", 23: "left_hip", 24: "right_hip",
        25: "left_knee", 26: "right_knee", 27: "left_ankle",
        28: "right_ankle"
    }

    def __init__(self, static_mode=False, model_complexity=1,
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def detect(self, frame_rgb):
        """Run pose detection on an RGB frame.

        Returns a dict mapping landmark name to (x, y, z, visibility)
        in pixel coordinates, or None if no pose detected.
        """
        results = self.pose.process(frame_rgb)
        if results.pose_landmarks is None:
            return None

        h, w, _ = frame_rgb.shape
        landmarks = {}
        for idx, name in self.LANDMARK_NAMES.items():
            lm = results.pose_landmarks.landmark[idx]
            landmarks[name] = np.array([lm.x * w, lm.y * h, lm.z, lm.visibility])

        return landmarks

    def get_raw_results(self, frame_rgb):
        """Return raw MediaPipe results for drawing."""
        return self.pose.process(frame_rgb)

    def draw_landmarks(self, frame, results):
        """Draw pose landmarks on a BGR frame."""
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style(),
            )

    def release(self):
        """Release pose estimator resources."""
        self.pose.close()
