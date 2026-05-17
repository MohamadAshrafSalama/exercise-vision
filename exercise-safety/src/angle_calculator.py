"""Joint angle computation from pose landmarks."""

import numpy as np


class AngleCalculator:
    """Computes joint angles from 2D/3D landmark positions."""

    # Joint triplets: (point_a, vertex, point_b)
    JOINT_DEFINITIONS = {
        "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
        "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
        "left_shoulder": ("left_elbow", "left_shoulder", "left_hip"),
        "right_shoulder": ("right_elbow", "right_shoulder", "right_hip"),
        "left_hip": ("left_shoulder", "left_hip", "left_knee"),
        "right_hip": ("right_shoulder", "right_hip", "right_knee"),
        "left_knee": ("left_hip", "left_knee", "left_ankle"),
        "right_knee": ("right_hip", "right_knee", "right_ankle"),
        "left_ankle": ("left_knee", "left_ankle", "left_hip"),
        "right_ankle": ("right_knee", "right_ankle", "right_hip"),
    }

    @staticmethod
    def compute_angle(point_a, vertex, point_b):
        """Compute the angle at vertex formed by point_a-vertex-point_b.

        Uses only x, y coordinates (first two elements).
        Returns angle in degrees [0, 180].
        """
        a = np.array(point_a[:2])
        v = np.array(vertex[:2])
        b = np.array(point_b[:2])

        va = a - v
        vb = b - v

        cos_angle = np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-8)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_angle))
        return angle

    def compute_all_angles(self, landmarks):
        """Compute all defined joint angles from landmarks dict.

        Returns a dict mapping joint name to angle in degrees.
        """
        angles = {}
        for joint_name, (a_name, v_name, b_name) in self.JOINT_DEFINITIONS.items():
            if a_name in landmarks and v_name in landmarks and b_name in landmarks:
                angle = self.compute_angle(
                    landmarks[a_name], landmarks[v_name], landmarks[b_name]
                )
                angles[joint_name] = round(angle, 1)
        return angles

    @staticmethod
    def compute_torso_lean(landmarks):
        """Compute forward lean angle of the torso relative to vertical.

        Uses midpoint of shoulders and midpoint of hips.
        Returns angle in degrees (0 = upright, positive = forward lean).
        """
        if not all(k in landmarks for k in
                   ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]):
            return None

        mid_shoulder = (landmarks["left_shoulder"][:2] + landmarks["right_shoulder"][:2]) / 2
        mid_hip = (landmarks["left_hip"][:2] + landmarks["right_hip"][:2]) / 2

        torso_vec = mid_shoulder - mid_hip
        vertical = np.array([0, -1])  # image y-axis points down

        cos_angle = np.dot(torso_vec, vertical) / (
            np.linalg.norm(torso_vec) * np.linalg.norm(vertical) + 1e-8
        )
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return round(np.degrees(np.arccos(cos_angle)), 1)

    @staticmethod
    def compute_knee_displacement(landmarks):
        """Compute lateral displacement between knees and ankles.

        Used to detect knee valgus. Returns (left_offset, right_offset)
        where positive means knee is inward relative to ankle.
        """
        if not all(k in landmarks for k in
                   ["left_knee", "right_knee", "left_ankle", "right_ankle"]):
            return None, None

        left_offset = landmarks["left_ankle"][0] - landmarks["left_knee"][0]
        right_offset = landmarks["right_knee"][0] - landmarks["right_ankle"][0]

        return round(left_offset, 1), round(right_offset, 1)
