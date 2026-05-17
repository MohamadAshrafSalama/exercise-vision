"""
Repetition counting and error logging.

Tracks the user's exercise repetitions by monitoring a designated joint
angle crossing defined thresholds, and accumulates per-rep error statistics.
"""

import numpy as np
from collections import defaultdict


class ErrorTracker:
    """Count reps and track form errors across an exercise session."""

    def __init__(self, error_classes, rep_angle_joint=(7, 9, 11),
                 rep_angle_range=(40, 160)):
        self.error_classes = error_classes
        self.rep_angle_joint = rep_angle_joint
        self.low_threshold, self.high_threshold = rep_angle_range

        self.rep_count = 0
        self.total_errors = 0
        self.error_counts = defaultdict(int)
        self.per_rep_errors = []
        self._current_rep_errors = defaultdict(int)

        # State machine for rep detection
        self._phase = "idle"  # idle -> descending -> ascending -> idle
        self._prev_angle = None

    def update(self, keypoints, errors):
        """Update tracker with current frame data.

        Parameters
        ----------
        keypoints : np.ndarray
            Smoothed keypoints (N, 4).
        errors : dict
            Detected errors for current window.
        """
        # Track errors
        for err_name in errors:
            self.error_counts[err_name] += 1
            self._current_rep_errors[err_name] += 1
            self.total_errors += 1

        # Rep counting via angle thresholds
        self._update_rep_count(keypoints)

    def _update_rep_count(self, keypoints):
        a_idx, b_idx, c_idx = self.rep_angle_joint
        vis = min(keypoints[a_idx, 3], keypoints[b_idx, 3],
                  keypoints[c_idx, 3])
        if vis < 0.5:
            return

        a = keypoints[a_idx, :3]
        b = keypoints[b_idx, :3]
        c = keypoints[c_idx, :3]
        angle = self._compute_angle(a, b, c)

        if self._prev_angle is None:
            self._prev_angle = angle
            return

        if self._phase == "idle" and angle < self.low_threshold:
            self._phase = "descending"
        elif self._phase == "descending" and angle > self.high_threshold:
            self._phase = "ascending"
        elif self._phase == "ascending" and angle < self.low_threshold:
            # Completed one rep
            self.rep_count += 1
            self.per_rep_errors.append(dict(self._current_rep_errors))
            self._current_rep_errors = defaultdict(int)
            self._phase = "descending"

        self._prev_angle = angle

    @staticmethod
    def _compute_angle(a, b, c):
        ba = a - b
        bc = c - b
        cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        cosine = np.clip(cosine, -1.0, 1.0)
        return float(np.degrees(np.arccos(cosine)))

    @property
    def stats(self):
        return {
            "rep_count": self.rep_count,
            "total_errors": self.total_errors,
            "error_counts": dict(self.error_counts),
            "per_rep_errors": self.per_rep_errors,
        }

    def reset(self):
        self.rep_count = 0
        self.total_errors = 0
        self.error_counts = defaultdict(int)
        self.per_rep_errors = []
        self._current_rep_errors = defaultdict(int)
        self._phase = "idle"
        self._prev_angle = None

    def summary(self):
        """Return a human-readable summary string."""
        lines = [
            f"Total reps: {self.rep_count}",
            f"Total errors: {self.total_errors}",
            "Error breakdown:",
        ]
        for err_name, count in sorted(self.error_counts.items(),
                                       key=lambda x: -x[1]):
            lines.append(f"  {err_name}: {count}")
        return "\n".join(lines)
