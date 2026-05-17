"""
Visualize skeleton overlays and keypoint sequence plots from the dataset.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# MediaPipe Pose connections (subset of major body connections)
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # arms
    (11, 23), (12, 24), (23, 24),                        # torso
    (23, 25), (25, 27), (24, 26), (26, 28),              # legs
    (0, 1), (1, 2), (2, 3), (3, 7),                      # face right
    (0, 4), (4, 5), (5, 6), (6, 8),                      # face left
    (9, 10),                                              # mouth
    (15, 17), (15, 19), (15, 21),                         # left hand
    (16, 18), (16, 20), (16, 22),                         # right hand
    (27, 29), (27, 31), (28, 30), (28, 32),              # feet
]


def load_keypoints(filepath):
    """Load keypoints and reshape to (T, 33, 4)."""
    kp = np.load(filepath)
    return kp.reshape(-1, 33, 4)


def draw_skeleton(ax, landmarks, color="blue"):
    """Draw a single frame skeleton on a matplotlib axis.

    Args:
        ax: Matplotlib axis.
        landmarks: Array of shape (33, 4) — x, y, z, visibility.
        color: Line and point color.
    """
    xs = landmarks[:, 0]
    ys = landmarks[:, 1]
    vis = landmarks[:, 3]

    # Draw connections
    for (i, j) in POSE_CONNECTIONS:
        if vis[i] > 0.5 and vis[j] > 0.5:
            ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color=color, linewidth=1.5, alpha=0.7)

    # Draw landmarks
    visible = vis > 0.5
    ax.scatter(xs[visible], ys[visible], c=color, s=15, zorder=5)

    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)  # Invert y-axis (image coordinates)
    ax.set_aspect("equal")


def visualize_skeleton_sequence(keypoints, title="", num_frames=6, output_path=None):
    """Show skeleton at evenly spaced frames from a sequence."""
    T = len(keypoints)
    indices = np.linspace(0, T - 1, num_frames, dtype=int)

    fig, axes = plt.subplots(1, num_frames, figsize=(3 * num_frames, 4))
    if num_frames == 1:
        axes = [axes]

    for ax, idx in zip(axes, indices):
        draw_skeleton(ax, keypoints[idx])
        ax.set_title(f"Frame {idx}")
        ax.axis("off")

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")
    plt.close()


def plot_landmark_trajectory(keypoints, landmark_idx=0, title="", output_path=None):
    """Plot x, y coordinates of a specific landmark over time."""
    x_coords = keypoints[:, landmark_idx, 0]
    y_coords = keypoints[:, landmark_idx, 1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax1.plot(x_coords, linewidth=1)
    ax1.set_ylabel("X coordinate")
    ax1.set_title(f"{title} - Landmark {landmark_idx}")

    ax2.plot(y_coords, linewidth=1)
    ax2.set_ylabel("Y coordinate")
    ax2.set_xlabel("Frame")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize dataset samples.")
    parser.add_argument("--keypoint_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="figures")
    parser.add_argument("--num_samples", type=int, default=3,
                        help="Number of samples to visualize per class.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for class_name in sorted(os.listdir(args.keypoint_dir)):
        class_path = os.path.join(args.keypoint_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        npy_files = sorted([f for f in os.listdir(class_path) if f.endswith(".npy")])

        for fname in npy_files[:args.num_samples]:
            kp = load_keypoints(os.path.join(class_path, fname))
            sample_name = os.path.splitext(fname)[0]

            visualize_skeleton_sequence(
                kp,
                title=f"{class_name}/{sample_name}",
                output_path=os.path.join(args.output_dir, f"skeleton_{class_name}_{sample_name}.png"),
            )

            # Plot nose landmark (index 0) trajectory
            plot_landmark_trajectory(
                kp,
                landmark_idx=0,
                title=f"{class_name}/{sample_name}",
                output_path=os.path.join(args.output_dir, f"trajectory_{class_name}_{sample_name}.png"),
            )

    print("Visualization complete.")


if __name__ == "__main__":
    main()


def overlay_sequence(keypoints, num_overlays=10, output_path=None):
    """Overlay multiple frames on a single plot to show movement."""
    T = len(keypoints)
    indices = np.linspace(0, T - 1, num_overlays, dtype=int)
    fig, ax = plt.subplots(figsize=(6, 6))
    cmap = plt.cm.viridis
    for i, idx in enumerate(indices):
        color = cmap(i / len(indices))
        draw_skeleton(ax, keypoints[idx], color=color)
    ax.set_title("Movement Overlay")
    ax.axis("off")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150)
    plt.close()
