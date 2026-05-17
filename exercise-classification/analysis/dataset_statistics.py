"""
Compute and display dataset statistics: class distribution, sequence lengths,
keypoint detection quality, and feature distributions.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def analyze_keypoints(keypoint_dir):
    """Analyze raw keypoint files for quality metrics."""
    class_counts = {}
    sequence_lengths = {}
    visibility_scores = {}

    for class_name in sorted(os.listdir(keypoint_dir)):
        class_path = os.path.join(keypoint_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        npy_files = [f for f in os.listdir(class_path) if f.endswith(".npy")]
        class_counts[class_name] = len(npy_files)
        sequence_lengths[class_name] = []
        visibility_scores[class_name] = []

        for fname in sorted(npy_files):
            kp = np.load(os.path.join(class_path, fname))
            sequence_lengths[class_name].append(len(kp))

            # Visibility is every 4th column (index 3, 7, 11, ...)
            vis = kp[:, 3::4]
            mean_vis = np.mean(vis)
            visibility_scores[class_name].append(mean_vis)

    return class_counts, sequence_lengths, visibility_scores


def print_statistics(class_counts, sequence_lengths, visibility_scores):
    """Print summary statistics to stdout."""
    total = sum(class_counts.values())
    print(f"Total videos: {total}")
    print(f"Classes: {len(class_counts)}")
    print()

    for cls, count in class_counts.items():
        lengths = sequence_lengths[cls]
        vis = visibility_scores[cls]
        print(f"  {cls}:")
        print(f"    Count: {count} ({100 * count / total:.1f}%)")
        print(f"    Sequence length: min={min(lengths)}, max={max(lengths)}, "
              f"mean={np.mean(lengths):.1f}, std={np.std(lengths):.1f}")
        print(f"    Mean visibility: {np.mean(vis):.3f} (std={np.std(vis):.3f})")
        print()


def plot_distributions(sequence_lengths, visibility_scores, output_dir):
    """Generate distribution plots."""
    os.makedirs(output_dir, exist_ok=True)

    # Sequence length distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    for cls, lengths in sequence_lengths.items():
        ax.hist(lengths, bins=20, alpha=0.6, label=cls)
    ax.set_xlabel("Sequence Length (frames)")
    ax.set_ylabel("Count")
    ax.set_title("Sequence Length Distribution by Class")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sequence_lengths.png"), dpi=150)
    plt.close()

    # Visibility score distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    for cls, vis in visibility_scores.items():
        ax.hist(vis, bins=20, alpha=0.6, label=cls)
    ax.set_xlabel("Mean Landmark Visibility")
    ax.set_ylabel("Count")
    ax.set_title("Keypoint Detection Quality by Class")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "visibility_scores.png"), dpi=150)
    plt.close()

    print(f"Plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Compute dataset statistics.")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root data directory containing keypoints/ subfolder.")
    parser.add_argument("--output_dir", type=str, default="figures",
                        help="Directory to save plots.")
    args = parser.parse_args()

    keypoint_dir = os.path.join(args.data_dir, "keypoints")
    if not os.path.isdir(keypoint_dir):
        keypoint_dir = args.data_dir

    class_counts, seq_lengths, vis_scores = analyze_keypoints(keypoint_dir)
    print_statistics(class_counts, seq_lengths, vis_scores)
    plot_distributions(seq_lengths, vis_scores, args.output_dir)


if __name__ == "__main__":
    main()


def plot_confusion_matrix(y_true, y_pred, class_names, output_path=None):
    """Plot a confusion matrix heatmap."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150)
    plt.close()
