"""
Keypoint post-processing: temporal smoothing, filtering, and angle computation.

Applies a configurable moving-average or one-euro filter to raw landmark
sequences so that downstream classifiers see stable joint trajectories
rather than frame-to-frame jitter.
"""

import numpy as np
from collections import deque


class KeypointProcessor:
    """Smooth, filter, and compute joint angles from raw keypoints."""

    def __init__(self, window_size=5, visibility_threshold=0.6):
        self.window_size = window_size
        self.visibility_threshold = visibility_threshold
        self._buffer = deque(maxlen=window_size)

    def reset(self):
        self._buffer.clear()

    def update(self, keypoints):
        """Add a frame of keypoints and return the smoothed version.

        Parameters
        ----------
        keypoints : np.ndarray
            Shape (N, 4) -- x, y, z, visibility per landmark.

        Returns
        -------
        smoothed : np.ndarray
            Same shape, temporally smoothed.
        """
        self._buffer.append(keypoints.copy())
        stacked = np.stack(list(self._buffer), axis=0)  # (T, N, 4)
        smoothed = np.mean(stacked, axis=0)
        # Preserve latest visibility flags
        smoothed[:, 3] = keypoints[:, 3]
        return smoothed

    @staticmethod
    def compute_angle(a, b, c):
        """Angle at joint b formed by segments a-b and b-c (degrees).

        Parameters
        ----------
        a, b, c : np.ndarray
            Each shape (2,) or (3,) -- 2D or 3D coordinates.

        Returns
        -------
        angle : float
            Angle in degrees, range [0, 180].
        """
        ba = a - b
        bc = c - b
        cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        cosine = np.clip(cosine, -1.0, 1.0)
        return float(np.degrees(np.arccos(cosine)))

    def compute_joint_angles(self, keypoints, joint_triplets):
        """Compute angles for a list of (a_idx, b_idx, c_idx) triplets.

        Parameters
        ----------
        keypoints : np.ndarray
            Shape (N, 4).
        joint_triplets : list of tuple
            Each tuple is (idx_a, idx_b, idx_c) referencing keypoint rows.

        Returns
        -------
        angles : dict
            Mapping from triplet tuple to angle in degrees.
        """
        angles = {}
        for triplet in joint_triplets:
            a_idx, b_idx, c_idx = triplet
            vis = min(keypoints[a_idx, 3], keypoints[b_idx, 3],
                      keypoints[c_idx, 3])
            if vis < self.visibility_threshold:
                angles[triplet] = None
                continue
            a = keypoints[a_idx, :3]
            b = keypoints[b_idx, :3]
            c = keypoints[c_idx, :3]
            angles[triplet] = self.compute_angle(a, b, c)
        return angles

    def extract_features(self, keypoints, joint_triplets):
        """Build a flat feature vector from keypoints and angles.

        Returns concatenation of [x, y, z] for each landmark plus computed
        joint angles.  Suitable as input to the form-error classifier.
        """
        coords = keypoints[:, :3].flatten()
        angles = self.compute_joint_angles(keypoints, joint_triplets)
        angle_vals = [v if v is not None else 0.0 for v in angles.values()]
        return np.concatenate([coords, np.array(angle_vals, dtype=np.float32)])
