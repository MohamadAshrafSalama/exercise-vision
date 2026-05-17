"""
Baseline LSTM model for exercise form classification.

Binary classifier that takes a sequence of MediaPipe pose keypoints
and predicts whether the exercise form is correct or incorrect.
"""

import torch
import torch.nn as nn


class ExerciseLSTM(nn.Module):
    """LSTM-based binary classifier for keypoint sequences.

    Args:
        input_size: Number of features per timestep (default: 132 for MediaPipe).
        hidden_size: LSTM hidden state dimension.
        num_layers: Number of stacked LSTM layers.
        dropout: Dropout rate between LSTM layers and before the output layer.
        bidirectional: Whether to use a bidirectional LSTM.
    """

    def __init__(self, input_size=132, hidden_size=64, num_layers=1,
                 dropout=0.3, bidirectional=False):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * self.num_directions, 1)

    def forward(self, x):
        """Forward pass.

        Args:
            x: Tensor of shape (batch, seq_len, input_size).

        Returns:
            Tensor of shape (batch,) with logits.
        """
        lstm_out, (h_n, _) = self.lstm(x)

        if self.bidirectional:
            hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            hidden = h_n[-1]

        hidden = self.dropout(hidden)
        logits = self.fc(hidden).squeeze(-1)
        return logits


def build_model(config=None):
    """Convenience function to build a model from a config dict."""
    if config is None:
        config = {}

    model = ExerciseLSTM(
        input_size=config.get("input_size", 132),
        hidden_size=config.get("hidden_size", 64),
        num_layers=config.get("num_layers", 1),
        dropout=config.get("dropout", 0.3),
        bidirectional=config.get("bidirectional", False),
    )
    return model


class ExerciseGRU(nn.Module):
    """GRU variant for comparison experiments."""
    def __init__(self, input_size=132, hidden_size=64, num_layers=1, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, h_n = self.gru(x)
        out = self.dropout(h_n[-1])
        return self.fc(out).squeeze(-1)
