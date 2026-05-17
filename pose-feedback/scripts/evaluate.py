"""
Evaluate a trained model on a test dataset and print metrics.

Usage:
    python scripts/evaluate.py --data-root data/squat --checkpoint models/lstm_best.pt
"""

import argparse
import json
import numpy as np
import torch
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    classification_report,
)

from src.training.dataset import build_dataloaders
from src.training.trainer import build_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate form-error model")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arch", default="lstm", choices=["lstm", "conv1d"])
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_loader = build_dataloaders(
        args.data_root,
        batch_size=args.batch_size,
        window_size=args.window_size,
    )

    sample_features, sample_targets = next(iter(test_loader))
    input_dim = sample_features.shape[-1]
    num_classes = sample_targets.shape[-1]

    model = build_model(args.arch, input_dim, num_classes)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for features, targets in test_loader:
            features = features.to(device)
            logits = model(features)
            preds = (torch.sigmoid(logits) > args.threshold).float()
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    macro_f1 = f1_score(all_targets, all_preds, average="macro",
                        zero_division=0)
    micro_f1 = f1_score(all_targets, all_preds, average="micro",
                        zero_division=0)
    precision = precision_score(all_targets, all_preds, average="macro",
                                zero_division=0)
    recall = recall_score(all_targets, all_preds, average="macro",
                          zero_division=0)

    print(f"Macro F1:  {macro_f1:.4f}")
    print(f"Micro F1:  {micro_f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print()
    print(classification_report(all_targets, all_preds, zero_division=0))

    if args.output:
        results = {
            "macro_f1": float(macro_f1),
            "micro_f1": float(micro_f1),
            "precision": float(precision),
            "recall": float(recall),
        }
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
