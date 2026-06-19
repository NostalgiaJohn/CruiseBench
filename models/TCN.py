import torch.nn as nn

from .baseline_utils import initialize_modules


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            dilation: int,
            dropout: float,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(self.net(x) + self.downsample(x))


class TCN(nn.Module):
    def __init__(
            self,
            sensors: int,
            hidden_dim: int,
            num_layers: int,
            kernel_size: int,
            pred_len: int,
            dropout: float,
    ):
        super().__init__()
        self.name = "TCN"
        self.pred_len = pred_len

        layers = []
        in_channels = sensors
        for layer_idx in range(num_layers):
            dilation = 2 ** layer_idx
            layers.append(
                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            in_channels = hidden_dim

        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, pred_len)

    def initialize_parameters(self, method: str = "default") -> None:
        initialize_modules(self, method)

    def forward(self, x_enc):
        x = x_enc.transpose(1, 2)
        x = self.network(x)
        last_state = x[:, :, -1]
        return self.head(last_state)
