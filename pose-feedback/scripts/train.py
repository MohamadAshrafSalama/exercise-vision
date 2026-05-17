"""
Train a form-error classifier on annotated exercise data.

Usage:
    python scripts/train.py --data-root data/squat --arch lstm --epochs 50
"""

import argparse
import os
import yaml
import torch

from src.training.dataset import build_dataloaders
from src.training.trainer import build_model, Trainer


def main():
    parser = argparse.ArgumentParser(description="Train form-error classifier")
    parser.add_argument("--data-root", required=True,
                        help="Path to annotated dataset")
    parser.add_argument("--config", default=None,
                        help="Exercise config YAML (uses error_classes)")
    parser.add_argument("--arch", default="lstm", choices=["lstm", "conv1d"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--save-dir", default="models/")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Using device: {device}")

    # Load config if provided
    num_classes = None
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        num_classes = len(config["error_classes"])

    # Build data loaders
    train_loader, val_loader, test_loader = build_dataloaders(
        args.data_root,
        batch_size=args.batch_size,
        window_size=args.window_size,
    )

    # Infer dimensions from dataset
    sample_features, sample_targets = next(iter(train_loader))
    input_dim = sample_features.shape[-1]
    if num_classes is None:
        num_classes = sample_targets.shape[-1]

    print(f"Input dim: {input_dim}, Num classes: {num_classes}")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    # Build model
    model = build_model(
        args.arch, input_dim, num_classes,
        hidden_dim=args.hidden_dim if args.arch == "lstm" else None,
    )
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.arch}, Parameters: {param_count:,}")

    # Train
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, f"{args.arch}_best.pt")

    trainer = Trainer(model, train_loader, val_loader, lr=args.lr,
                      device=device)
    best_f1 = trainer.fit(epochs=args.epochs, save_path=save_path)
    print(f"Best validation F1: {best_f1:.4f}")

    # Evaluate on test set
    model.load_state_dict(torch.load(save_path, map_location=device))
    trainer.model = model.to(device)
    test_loss, test_f1 = trainer.evaluate(test_loader)
    print(f"Test loss: {test_loss:.4f}, Test F1: {test_f1:.4f}")


if __name__ == "__main__":
    main()
