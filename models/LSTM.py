import torch.nn as nn

from .baseline_utils import initialize_modules, initialize_recurrent_module


class LSTM(nn.Module):
    def __init__(
            self,
            sensors: int,
            hidden_dim: int,
            num_layers: int,
            pred_len: int,
            dropout: float,
    ):
        super().__init__()
        self.name = "LSTM"
        self.pred_len = pred_len
        recurrent_dropout = dropout if num_layers > 1 else 0.0

        self.encoder = nn.LSTM(
            input_size=sensors,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pred_len),
        )

    def initialize_parameters(self, method: str = "default") -> None:
        initialize_recurrent_module(self.encoder, method)
        initialize_modules(self.norm, method)
        initialize_modules(self.head, method)

    def forward(self, x_enc):
        sequence_out, _ = self.encoder(x_enc)
        last_state = self.norm(sequence_out[:, -1, :])
        return self.head(last_state)
