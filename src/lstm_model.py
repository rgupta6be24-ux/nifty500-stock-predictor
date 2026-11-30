"""Small PyTorch LSTM for next-bar direction.

Input per sample: the last SEQ bars of one stock, each bar described by a few
per-bar numbers (its return, relative volume, how it compared with the market,
cross-sectional rank, market return). The LSTM reads them oldest to newest.
Its last hidden state is joined with the "snapshot" features at the prediction bar
(volatility, multi-bar returns, time of day, ...) and passed to a small output layer.
"""
import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    def __init__(self, n_seq_feats, n_static_feats, hidden=64, layers=2, dropout=0.3, kind="lstm"):
        super().__init__()
        self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(n_seq_feats, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static_feats, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, seq, static):
        _, h = self.rnn(seq)
        h = h[0] if isinstance(h, tuple) else h
        return self.head(torch.cat([h[-1], static], dim=1)).squeeze(1)  # logit of "next bar goes up"
