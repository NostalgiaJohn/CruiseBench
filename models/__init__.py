from .GRU import GRU
from .LSTM import LSTM
from .TCN import TCN
from .TSMixer import TSMixer


MODEL_CHOICES = ["LSTM", "GRU", "TCN", "TSMixer"]
PARAM_INIT_CHOICES = [
    "default",
    "xavier_uniform",
    "xavier_normal",
    "kaiming_uniform",
    "kaiming_normal",
    "orthogonal",
]
