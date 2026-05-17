"""
Training loop for the form-error classifier.

Supports both LSTM and 1D-CNN backbones.  The classifier takes a window
of keypoint feature vectors and outputs a multi-label prediction
indicating which form errors are present.
"""

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score


class LSTMClassifier(nn.Module):
    """Bidirectional LSTM for temporal form-error classification."""

    def __init__(self, input_dim, hidden_dim=128, num_layers=2,
                 num_classes=15, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        # x: (B, T, D)
        out, _ = self.lstm(x)
        # Use last timestep output
        last = out[:, -1, :]
        return self.classifier(last)


class Conv1DClassifier(nn.Module):
    """1D convolutional classifier over temporal keypoint sequences."""

    def __init__(self, input_dim, num_classes=15, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: (B, T, D) -> (B, D, T) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.features(x).squeeze(-1)
        return self.classifier(x)


def build_model(arch, input_dim, num_classes, **kwargs):
    if arch == "lstm":
        return LSTMClassifier(input_dim, num_classes=num_classes, **kwargs)
    elif arch == "conv1d":
        return Conv1DClassifier(input_dim, num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown architecture: {arch}")


class Trainer:
    """Training and evaluation manager."""

    def __init__(self, model, train_loader, val_loader, lr=1e-3,
                 device="cpu"):
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", patience=5, factor=0.5,
        )

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        count = 0
        for features, targets in tqdm(self.train_loader, desc="train"):
            features = features.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(features)
            loss = self.criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item() * features.size(0)
            count += features.size(0)

        return total_loss / count

    @torch.no_grad()
    def evaluate(self, loader=None):
        if loader is None:
            loader = self.val_loader
        self.model.eval()
        all_preds = []
        all_targets = []
        total_loss = 0
        count = 0

        for features, targets in loader:
            features = features.to(self.device)
            targets = targets.to(self.device)

            logits = self.model(features)
            loss = self.criterion(logits, targets)
            total_loss += loss.item() * features.size(0)
            count += features.size(0)

            preds = (torch.sigmoid(logits) > 0.5).float()
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        f1 = f1_score(all_targets, all_preds, average="macro",
                      zero_division=0)

        return total_loss / count, f1

    def fit(self, epochs=50, save_path=None):
        best_f1 = 0
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch()
            val_loss, val_f1 = self.evaluate()
            self.scheduler.step(val_f1)

            print(f"Epoch {epoch}/{epochs} - "
                  f"train_loss: {train_loss:.4f} - "
                  f"val_loss: {val_loss:.4f} - "
                  f"val_f1: {val_f1:.4f}")

            if val_f1 > best_f1:
                best_f1 = val_f1
                if save_path:
                    torch.save(self.model.state_dict(), save_path)
                    print(f"  Saved best model (F1={best_f1:.4f})")

        return best_f1
