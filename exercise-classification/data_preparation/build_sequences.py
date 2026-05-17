"""
Build fixed-length sliding window sequences from extracted keypoint arrays.

Takes per-video keypoint files and produces windowed sequences suitable
for training temporal models (LSTM, GRU, Transformer, etc.).
"""

import argparse
import os
import numpy as np
from tqdm import tqdm


def sliding_window(data, window_size, stride):
    """Generate sliding window segments from a time-series array.

    Args:
        data: np.ndarray of shape (T, features).
        window_size: Number of frames per window.
        stride: Step size between consecutive windows.

    Returns:
        np.ndarray of shape (N, window_size, features).
    """
    sequences = []
    for start in range(0, len(data) - window_size + 1, stride):
        sequences.append(data[start:start + window_size])
    return np.array(sequences) if sequences else np.empty((0, window_size, data.shape[1]))


def build_sequences_from_directory(keypoint_dir, window_size, stride):
    """Load keypoint files and build windowed sequences with labels.

    Args:
        keypoint_dir: Root directory with class subfolders containing .npy files.
        window_size: Number of frames per sequence window.
        stride: Step between consecutive windows.

    Returns:
        Tuple of (X, y) where X has shape (N, window_size, 132) and y has shape (N,).
    """
    class_map = {"incorrect": 0, "correct": 1}

    all_sequences = []
    all_labels = []

    for class_name, label in class_map.items():
        class_dir = os.path.join(keypoint_dir, class_name)
        if not os.path.isdir(class_dir):
            print(f"Warning: class directory not found: {class_dir}")
            continue

        npy_files = sorted([f for f in os.listdir(class_dir) if f.endswith(".npy")])
        print(f"Class '{class_name}' (label={label}): {len(npy_files)} keypoint files")

        for fname in tqdm(npy_files, desc=class_name):
            filepath = os.path.join(class_dir, fname)
            keypoints = np.load(filepath)

            if len(keypoints) < window_size:
                # Pad short sequences by repeating the last frame
                pad_count = window_size - len(keypoints)
                padding = np.tile(keypoints[-1:], (pad_count, 1))
                keypoints = np.concatenate([keypoints, padding], axis=0)

            windows = sliding_window(keypoints, window_size, stride)
            all_sequences.append(windows)
            all_labels.extend([label] * len(windows))

    X = np.concatenate(all_sequences, axis=0)
    y = np.array(all_labels, dtype=np.int64)

    return X, y


def main():
    parser = argparse.ArgumentParser(
        description="Build sliding window sequences from keypoint arrays."
    )
    parser.add_argument(
        "--keypoint_dir", type=str, required=True,
        help="Directory containing class subfolders with .npy keypoint files."
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for sequence arrays."
    )
    parser.add_argument(
        "--window_size", type=int, default=30,
        help="Number of frames per sequence window (default: 30)."
    )
    parser.add_argument(
        "--stride", type=int, default=15,
        help="Stride between consecutive windows (default: 15)."
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    X, y = build_sequences_from_directory(
        args.keypoint_dir, args.window_size, args.stride
    )

    print(f"Total sequences: {len(X)}")
    print(f"Class distribution: incorrect={np.sum(y == 0)}, correct={np.sum(y == 1)}")

    np.save(os.path.join(args.output_dir, "X_all.npy"), X)
    np.save(os.path.join(args.output_dir, "y_all.npy"), y)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()


def normalize_keypoints(keypoints):
    """Normalize x,y coordinates to [0,1] range relative to bounding box."""
    reshaped = keypoints.reshape(-1, 33, 4)
    x_coords = reshaped[:, :, 0]
    y_coords = reshaped[:, :, 1]
    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()
    if x_max - x_min > 0:
        reshaped[:, :, 0] = (x_coords - x_min) / (x_max - x_min)
    if y_max - y_min > 0:
        reshaped[:, :, 1] = (y_coords - y_min) / (y_max - y_min)
    return reshaped.reshape(-1, 132)


def augment_sequence(sequence, noise_std=0.01):
    """Add gaussian noise to keypoint coordinates for data augmentation."""
    noise = np.random.normal(0, noise_std, sequence.shape)
    # Only add noise to x, y, z (not visibility)
    mask = np.ones(sequence.shape[-1], dtype=bool)
    mask[3::4] = False  # skip visibility columns
    augmented = sequence.copy()
    augmented[:, mask] += noise[:, mask]
    return augmented
