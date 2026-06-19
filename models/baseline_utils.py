import torch.nn as nn


PARAM_INITIALIZERS = {
    "xavier_uniform": nn.init.xavier_uniform_,
    "xavier_normal": nn.init.xavier_normal_,
    "kaiming_uniform": nn.init.kaiming_uniform_,
    "kaiming_normal": nn.init.kaiming_normal_,
    "orthogonal": nn.init.orthogonal_,
}


def _get_initializer(method: str):
    try:
        return PARAM_INITIALIZERS[method]
    except KeyError as exc:
        valid = ", ".join(["default", *PARAM_INITIALIZERS.keys()])
        raise ValueError(f"Unknown parameter initialization method '{method}'. Valid choices: {valid}.") from exc


def initialize_modules(module: nn.Module, method: str) -> None:
    if method == "default":
        return

    initializer = _get_initializer(method)
    for child in module.modules():
        if isinstance(child, (nn.Linear, nn.Conv1d)):
            initializer(child.weight)
            if child.bias is not None:
                nn.init.zeros_(child.bias)
        elif isinstance(child, (nn.LayerNorm, nn.BatchNorm1d)):
            if child.weight is not None:
                nn.init.ones_(child.weight)
            if child.bias is not None:
                nn.init.zeros_(child.bias)


def initialize_recurrent_module(module: nn.Module, method: str) -> None:
    if method == "default":
        return

    initializer = _get_initializer(method)
    for name, parameter in module.named_parameters():
        if "weight" in name:
            initializer(parameter)
        elif "bias" in name:
            nn.init.zeros_(parameter)
