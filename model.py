from torch import nn


class SpamMLP(nn.Module):
    """Small MLP that maps a TF-IDF vector to one spam logit."""

    def __init__(self, input_dim, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
