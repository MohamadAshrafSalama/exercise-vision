"""Visual overlay generation for exercise form feedback."""

import cv2
import numpy as np


# Severity color mapping (BGR)
SEVERITY_COLORS = {
    "info": (255, 200, 0),       # light blue
    "warning": (0, 200, 255),    # yellow-orange
    "danger": (0, 0, 255),       # red
    "good": (0, 255, 0),         # green
}

# Joint landmark positions for skeleton drawing
SKELETON_CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]


class FeedbackOverlay:
    """Generates visual overlays for exercise form feedback."""

    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.5
        self.thickness = 2

    def draw(self, frame, landmarks, angles, errors, rep_count, exercise_name):
        if landmarks is not None:
            error_joints = {e["joint"] for e in errors}
            error_severities = {e["joint"]: e["severity"] for e in errors}
            self._draw_skeleton(frame, landmarks, error_joints, error_severities)
            self._draw_angle_annotations(frame, landmarks, angles, error_joints)

        self._draw_error_panel(frame, errors)
        self._draw_status_bar(frame, rep_count, exercise_name, len(errors))

        return frame

    def _draw_skeleton(self, frame, landmarks, error_joints, error_severities):
        for start_name, end_name in SKELETON_CONNECTIONS:
            if start_name not in landmarks or end_name not in landmarks:
                continue
            pt1 = tuple(landmarks[start_name][:2].astype(int))
            pt2 = tuple(landmarks[end_name][:2].astype(int))
            color = SEVERITY_COLORS["good"]
            if start_name in error_joints:
                color = SEVERITY_COLORS.get(error_severities.get(start_name, "warning"),
                                            SEVERITY_COLORS["warning"])
            elif end_name in error_joints:
                color = SEVERITY_COLORS.get(error_severities.get(end_name, "warning"),
                                            SEVERITY_COLORS["warning"])
            cv2.line(frame, pt1, pt2, color, 3)

        for name, pos in landmarks.items():
            pt = tuple(pos[:2].astype(int))
            if name in error_joints:
                sev = error_severities.get(name, "warning")
                color = SEVERITY_COLORS.get(sev, SEVERITY_COLORS["warning"])
                cv2.circle(frame, pt, 8, color, -1)
                cv2.circle(frame, pt, 10, color, 2)
            else:
                cv2.circle(frame, pt, 5, SEVERITY_COLORS["good"], -1)

    def _draw_angle_annotations(self, frame, landmarks, angles, error_joints):
        for joint_name, angle in angles.items():
            if joint_name not in landmarks:
                continue
            pos = landmarks[joint_name][:2].astype(int)
            text_pos = (pos[0] + 15, pos[1] - 10)
            color = (255, 255, 255)
            if joint_name in error_joints:
                color = (0, 0, 255)
            cv2.putText(frame, f"{angle:.0f}", text_pos, self.font, 0.4, (0, 0, 0), 3)
            cv2.putText(frame, f"{angle:.0f}", text_pos, self.font, 0.4, color, 1)

    def _draw_error_panel(self, frame, errors):
        if not errors:
            return
        h, w = frame.shape[:2]
        panel_width = 280
        panel_x = w - panel_width - 10
        panel_y = 60

        overlay = frame.copy()
        panel_height = len(errors) * 35 + 20
        cv2.rectangle(overlay, (panel_x, panel_y),
                      (panel_x + panel_width, panel_y + panel_height),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        for i, error in enumerate(errors):
            y = panel_y + 25 + i * 35
            color = SEVERITY_COLORS.get(error["severity"], (255, 255, 255))
            severity_label = error["severity"].upper()
            cv2.putText(frame, f"[{severity_label}]", (panel_x + 8, y),
                        self.font, 0.4, color, 1)
            cv2.putText(frame, error["message"], (panel_x + 8, y + 16),
                        self.font, 0.35, (255, 255, 255), 1)

    def _draw_status_bar(self, frame, rep_count, exercise_name, error_count):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, exercise_name.upper(), (10, 32),
                    self.font, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Reps: {rep_count}", (w // 2 - 40, 32),
                    self.font, 0.6, (255, 255, 255), 2)
        if error_count == 0:
            status_text = "GOOD FORM"
            status_color = SEVERITY_COLORS["good"]
        else:
            status_text = f"{error_count} ERROR{'S' if error_count > 1 else ''}"
            status_color = SEVERITY_COLORS["danger"]
        cv2.putText(frame, status_text, (w - 160, 32),
                    self.font, 0.6, status_color, 2)
