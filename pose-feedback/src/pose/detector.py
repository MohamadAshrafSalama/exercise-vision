"""
Pose detection using MediaPipe Pose.

Wraps the MediaPipe holistic pose estimator and returns normalized
landmark coordinates suitable for downstream angle computation and
form-error classification.
"""

import cv2
import numpy as np
import mediapipe as mp


class PoseDetector:
    """Real-time pose detector backed by MediaPipe Pose."""

    # Landmark indices we care about (upper + lower body)
    LANDMARK_NAMES = [
        "nose", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hip",
        "right_hip", "left_knee", "right_knee", "left_ankle",
        "right_ankle", "left_heel", "right_heel",
    ]

    _MP_INDICES = {
        "nose": 0,
        "left_shoulder": 11, "right_shoulder": 12,
        "left_elbow": 13, "right_elbow": 14,
        "left_wrist": 15, "right_wrist": 16,
        "left_hip": 23, "right_hip": 24,
        "left_knee": 25, "right_knee": 26,
        "left_ankle": 27, "right_ankle": 28,
        "left_heel": 29, "right_heel": 30,
    }

    def __init__(self, static_image_mode=False, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame):
        """Return (N, 4) array of [x, y, z, visibility] for selected landmarks.

        Parameters
        ----------
        frame : np.ndarray
            BGR image from OpenCV.

        Returns
        -------
        keypoints : np.ndarray or None
            Shape (len(LANDMARK_NAMES), 4).  None when no pose detected.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        if results.pose_landmarks is None:
            return None

        landmarks = results.pose_landmarks.landmark
        keypoints = np.zeros((len(self.LANDMARK_NAMES), 4), dtype=np.float32)

        for i, name in enumerate(self.LANDMARK_NAMES):
            idx = self._MP_INDICES[name]
            lm = landmarks[idx]
            keypoints[i] = [lm.x, lm.y, lm.z, lm.visibility]

        return keypoints

    def detect_batch(self, frames):
        """Run detection on a list of frames."""
        return [self.detect(f) for f in frames]

    def close(self):
        self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
