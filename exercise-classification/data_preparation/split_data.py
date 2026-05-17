"""
Split sequence data into train, validation, and test sets.

Uses stratified splitting to preserve class ratios across all partitions.
"""

import argparse
import os
import numpy as np
from sklearn.model_selection import train_test_split


def load_sequences(sequence_dir):
    """Load the full sequence arrays."""
    X = np.load(os.path.join(sequence_dir, "X_all.npy"))
    y = np.load(os.path.join(sequence_dir, "y_all.npy"))
    return X, y


def create_splits(X, y, val_ratio=0.15, test_ratio=0.15, random_state=42):
    """Stratified train/val/test split.

    Args:
        X: Feature array of shape (N, window_size, features).
        y: Label array of shape (N,).
        val_ratio: Fraction of data for validation.
        test_ratio: Fraction of data for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Dictionary with train/val/test X and y arrays.
    """
    test_val_ratio = val_ratio + test_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_val_ratio, random_state=random_state, stratify=y
    )

    relative_val = val_ratio / test_val_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - relative_val),
        random_state=random_state, stratify=y_temp
    )

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Split sequence data into train/val/test sets."
    )
    parser.add_argument(
        "--sequence_dir", type=str, required=True,
        help="Directory containing X_all.npy and y_all.npy."
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for split arrays."
    )
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    X, y = load_sequences(args.sequence_dir)
    print(f"Loaded {len(X)} sequences")

    splits = create_splits(X, y, args.val_ratio, args.test_ratio, args.random_state)

    for name, arr in splits.items():
        path = os.path.join(args.output_dir, f"{name}.npy")
        np.save(path, arr)
        print(f"  {name}: {arr.shape}")

    print("Split complete.")


if __name__ == "__main__":
    main()
