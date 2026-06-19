import torch.nn as nn

from .baseline_utils import initialize_modules


class TFBatchNorm(nn.Module):
    """BatchNorm variant matching TensorFlow BatchNormalization(axis=[-2, -1])."""

    def __init__(self, seq_len: int, sensors: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(seq_len * sensors)

    def forward(self, x):
        batch_size, seq_len, sensors = x.shape
        x = self.bn(x.reshape(batch_size, -1))
        return x.view(batch_size, seq_len, sensors)


class TSMixerBlock(nn.Module):
    """TSMixer block with temporal and feature mixing branches."""

    def __init__(
        self,
        sensors: int,
        seq_len: int,
        norm_type: str,
        activation: str,
        dropout: float,
        ff_dim: int,
    ) -> None:
        super().__init__()
        if norm_type == "L":
            self.norm_temporal = nn.LayerNorm([seq_len, sensors])
            self.norm_feature = nn.LayerNorm([seq_len, sensors])
        else:
            self.norm_temporal = TFBatchNorm(seq_len, sensors)
            self.norm_feature = TFBatchNorm(seq_len, sensors)

        self.activation = self._get_activation(activation)
        self.temporal_linear = nn.Linear(seq_len, seq_len)
        self.temporal_dropout = nn.Dropout(dropout)
        self.feature_fc1 = nn.Linear(sensors, ff_dim)
        self.feature_dropout1 = nn.Dropout(dropout)
        self.feature_fc2 = nn.Linear(ff_dim, sensors)
        self.feature_dropout2 = nn.Dropout(dropout)

    @staticmethod
    def _get_activation(activation: str) -> nn.Module:
        if activation == "relu":
            return nn.ReLU()
        if activation == "gelu":
            return nn.GELU()
        return nn.Identity()

    def forward(self, x):
        residual = x
        mixed = self.norm_temporal(x).transpose(1, 2)
        mixed = self.activation(self.temporal_linear(mixed)).transpose(1, 2)
        x = residual + self.temporal_dropout(mixed)

        residual = x
        mixed = self.norm_feature(x)
        mixed = self.feature_fc1(mixed)
        mixed = self.activation(mixed)
        mixed = self.feature_dropout1(mixed)
        mixed = self.feature_fc2(mixed)
        return residual + self.feature_dropout2(mixed)


class TSMixer(nn.Module):
    """TSMixer baseline adapted to scalar RUL regression."""

    def __init__(
        self,
        sensors: int,
        e_layers: int,
        d_model: int,
        seq_len: int,
        pred_len: int,
        dropout: float,
        norm_type: str = "B",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.name = "TSMixer"
        self.pred_len = pred_len
        self.blocks = nn.ModuleList(
            [
                TSMixerBlock(
                    sensors=sensors,
                    seq_len=seq_len,
                    norm_type=norm_type,
                    activation=activation,
                    dropout=dropout,
                    ff_dim=d_model,
                )
                for _ in range(e_layers)
            ]
        )
        self.temporal_projection = nn.Linear(seq_len, pred_len)
        self.output_head = nn.Linear(sensors, pred_len)

    def initialize_parameters(self, method: str = "default") -> None:
        initialize_modules(self, method)

    def forward(self, x_enc):
        for block in self.blocks:
            x_enc = block(x_enc)

        horizon = self.temporal_projection(x_enc.transpose(1, 2)).transpose(1, 2)
        return self.output_head(horizon[:, -1, :])
