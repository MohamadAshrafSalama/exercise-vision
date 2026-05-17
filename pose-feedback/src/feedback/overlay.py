"""
Visual feedback overlay for real-time form correction.

Draws skeleton connections, highlights joints with errors in red,
and renders text callouts for each detected form error.
"""

import cv2
import numpy as np


# Skeleton edges as pairs of landmark indices
SKELETON_CONNECTIONS = [
    (1, 3), (3, 5),    # left arm
    (2, 4), (4, 6),    # right arm
    (1, 2),            # shoulders
    (1, 7), (2, 8),    # torso
    (7, 8),            # hips
    (7, 9), (9, 11),   # left leg
    (8, 10), (10, 12), # right leg
]

# Colors (BGR)
COLOR_OK = (0, 200, 0)
COLOR_ERROR = (0, 0, 220)
COLOR_SKELETON = (200, 200, 200)
COLOR_TEXT_BG = (40, 40, 40)


class OverlayRenderer:
    """Draw pose skeleton and form-error feedback on video frames."""

    def __init__(self, config):
        self.config = config
        self.error_display = {}  # persist error display across frames
        self.display_duration = config.get("error_display_frames", 30)
        self._frame_counter = 0

    def draw(self, frame, keypoints, errors, angles, stats):
        """Render overlays on a single frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image.
        keypoints : np.ndarray
            Shape (N, 4) smoothed keypoints.
        errors : dict
            Mapping from error name to confidence.
        angles : dict
            Joint angles computed for the current frame.
        stats : dict
            Rep count and error summary from ErrorTracker.

        Returns
        -------
        frame : np.ndarray
            Annotated frame.
        """
        h, w = frame.shape[:2]
        self._frame_counter += 1

        # Update error display state
        for err_name, conf in errors.items():
            self.error_display[err_name] = {
                "confidence": conf,
                "expires": self._frame_counter + self.display_duration,
            }

        # Remove expired errors
        self.error_display = {
            k: v for k, v in self.error_display.items()
            if v["expires"] > self._frame_counter
        }

        has_errors = len(self.error_display) > 0

        # Draw skeleton
        self._draw_skeleton(frame, keypoints, w, h, has_errors)

        # Draw keypoints
        self._draw_keypoints(frame, keypoints, w, h)

        # Draw error callouts
        self._draw_errors(frame, self.error_display, h)

        # Draw stats panel
        self._draw_stats(frame, stats)

        # Draw angle annotations
        self._draw_angles(frame, keypoints, angles, w, h)

        return frame

    def _draw_skeleton(self, frame, keypoints, w, h, has_errors):
        color = COLOR_ERROR if has_errors else COLOR_SKELETON
        for i, j in SKELETON_CONNECTIONS:
            if keypoints[i, 3] < 0.5 or keypoints[j, 3] < 0.5:
                continue
            pt1 = (int(keypoints[i, 0] * w), int(keypoints[i, 1] * h))
            pt2 = (int(keypoints[j, 0] * w), int(keypoints[j, 1] * h))
            cv2.line(frame, pt1, pt2, color, 2)

    def _draw_keypoints(self, frame, keypoints, w, h):
        for i in range(len(keypoints)):
            if keypoints[i, 3] < 0.5:
                continue
            pt = (int(keypoints[i, 0] * w), int(keypoints[i, 1] * h))
            cv2.circle(frame, pt, 5, COLOR_OK, -1)
            cv2.circle(frame, pt, 5, (255, 255, 255), 1)

    def _draw_errors(self, frame, error_display, frame_height):
        if not error_display:
            return

        y_offset = 60
        for err_name, info in error_display.items():
            conf = info["confidence"]
            text = f"{err_name}: {conf:.0%}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                        0.6, 2)[0]

            # Background rectangle
            cv2.rectangle(
                frame,
                (10, y_offset - text_size[1] - 5),
                (10 + text_size[0] + 10, y_offset + 5),
                COLOR_TEXT_BG, -1,
            )
            cv2.putText(frame, text, (15, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_ERROR, 2)
            y_offset += 30

    def _draw_stats(self, frame, stats):
        h, w = frame.shape[:2]
        rep_count = stats.get("rep_count", 0)
        total_errors = stats.get("total_errors", 0)

        text = f"Reps: {rep_count}  Errors: {total_errors}"
        cv2.putText(frame, text, (w - 280, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    def _draw_angles(self, frame, keypoints, angles, w, h):
        for triplet, angle in angles.items():
            if angle is None:
                continue
            mid_idx = triplet[1]
            if keypoints[mid_idx, 3] < 0.5:
                continue
            pt = (int(keypoints[mid_idx, 0] * w) + 10,
                  int(keypoints[mid_idx, 1] * h) - 10)
            cv2.putText(frame, f"{angle:.0f}", pt,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
