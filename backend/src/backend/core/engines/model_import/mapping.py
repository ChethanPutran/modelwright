"""Which PyTorch modules and tensor functions have an MGIR component, and with which parameters.

``module_op`` maps a module instance to ``(op, params)`` when the generated code for that component builds the same
module (so its weights bind by name); ``function_op`` maps a recorded tensor function. Anything else becomes an
external node (``core/engines/model_studio/external.py``). A mapping is only made when the component reproduces the module
exactly: a convolution with a non-zero padding mode, or an LSTM that is not batch-first
stays external rather than becoming a node that computes something else.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

Mapped = tuple[str, dict[str, Any]]

PAIR = 2
TRANSPOSE_ARGS = 3  # (tensor, dim0, dim1)
IDENTITY = "identity"  # the module passes its input through (nn.Identity); no node is made


def _int_or_pair(value: Any) -> int | list[int]:
    if isinstance(value, tuple | list):
        values = [int(v) for v in value]
        return values[0] if len(set(values)) == 1 else values
    return int(value)


def _single(value: Any) -> int | None:
    """One int from an int or a pair of equal ints, else None."""
    pair = _int_or_pair(value)
    return pair if isinstance(pair, int) else None


def _linear(m: nn.Linear) -> Mapped:
    return "core.nn.Linear@1", {
        "in_features": m.in_features,
        "out_features": m.out_features,
        "bias": m.bias is not None,
    }


def _conv(m: nn.Conv1d | nn.Conv2d) -> Mapped | None:
    if m.padding_mode != "zeros":
        return None
    op = "core.nn.Conv1d@1" if isinstance(m, nn.Conv1d) else "core.nn.Conv2d@1"
    padding: Any = m.padding if isinstance(m.padding, str) else _int_or_pair(m.padding)
    return op, {
        "in_channels": m.in_channels,
        "out_channels": m.out_channels,
        "kernel_size": _int_or_pair(m.kernel_size),
        "stride": _int_or_pair(m.stride),
        "padding": padding,
        "dilation": _int_or_pair(m.dilation),
        "groups": m.groups,
        "bias": m.bias is not None,
    }


def _conv_transpose(m: nn.ConvTranspose2d) -> Mapped | None:
    if m.groups != 1 or _single(m.dilation) != 1 or m.padding_mode != "zeros":
        return None
    return "core.nn.ConvTranspose2d@1", {
        "in_channels": m.in_channels,
        "out_channels": m.out_channels,
        "kernel_size": _int_or_pair(m.kernel_size),
        "stride": _int_or_pair(m.stride),
        "padding": _int_or_pair(m.padding),
        "output_padding": _int_or_pair(m.output_padding),
        "bias": m.bias is not None,
    }


def _pool(m: nn.MaxPool2d | nn.AvgPool2d) -> Mapped | None:
    if m.ceil_mode or (isinstance(m, nn.MaxPool2d) and (_single(m.dilation) != 1 or m.return_indices)):
        return None
    if isinstance(m, nn.AvgPool2d) and (not m.count_include_pad or m.divisor_override is not None):
        return None
    stride = _single(m.stride) if m.stride is not None else None
    if m.stride is not None and stride is None:
        return None
    op = "core.nn.MaxPool2d@1" if isinstance(m, nn.MaxPool2d) else "core.nn.AvgPool2d@1"
    return op, {"kernel_size": _int_or_pair(m.kernel_size), "stride": stride, "padding": _int_or_pair(m.padding)}


def _adaptive_avg(m: nn.AdaptiveAvgPool2d) -> Mapped | None:
    size = m.output_size
    if size is None or (isinstance(size, tuple | list) and None in size):
        return None
    return "core.nn.AdaptiveAvgPool2d@1", {"output_size": _int_or_pair(size)}


def _batchnorm(m: nn.BatchNorm1d | nn.BatchNorm2d) -> Mapped | None:
    if not m.affine or not m.track_running_stats or m.momentum is None:
        return None
    op = "core.nn.BatchNorm1d@1" if isinstance(m, nn.BatchNorm1d) else "core.nn.BatchNorm2d@1"
    return op, {"num_features": m.num_features, "eps": float(m.eps), "momentum": float(m.momentum)}


def _layernorm(m: nn.LayerNorm) -> Mapped | None:
    if len(m.normalized_shape) != 1 or not m.elementwise_affine or m.bias is None:
        return None
    return "core.nn.LayerNorm@1", {"normalized_shape": int(m.normalized_shape[0]), "eps": float(m.eps)}


def _groupnorm(m: nn.GroupNorm) -> Mapped | None:
    if not m.affine:
        return None
    return "core.nn.GroupNorm@1", {"num_groups": m.num_groups, "num_channels": m.num_channels, "eps": float(m.eps)}


def _rmsnorm(m: nn.Module) -> Mapped | None:
    shape: tuple[int, ...] = tuple(getattr(m, "normalized_shape", ()))
    eps = getattr(m, "eps", None)
    if len(shape) != 1 or eps is None or not getattr(m, "elementwise_affine", False):
        return None
    return "core.nn.RMSNorm@1", {"normalized_shape": int(shape[0]), "eps": float(eps)}


def _embedding(m: nn.Embedding) -> Mapped | None:
    if m.max_norm is not None or m.sparse or m.scale_grad_by_freq:
        return None
    return "core.nn.Embedding@1", {"num_embeddings": m.num_embeddings, "embedding_dim": m.embedding_dim}


def _recurrent(m: nn.LSTM | nn.GRU | nn.RNN) -> Mapped | None:
    if not m.batch_first or int(getattr(m, "proj_size", 0)) or getattr(m, "nonlinearity", "tanh") != "tanh":
        return None
    name = type(m).__name__
    return f"core.nn.{name}@1", {
        "input_size": m.input_size,
        "hidden_size": m.hidden_size,
        "num_layers": m.num_layers,
        "bias": m.bias,
        "dropout": float(m.dropout),
        "bidirectional": m.bidirectional,
    }


def _encoder_layer(m: nn.TransformerEncoderLayer) -> Mapped | None:
    activation = getattr(m, "activation", None)
    name = getattr(activation, "__name__", type(activation).__name__).lower()
    if not getattr(m.self_attn, "batch_first", False) or name not in ("gelu", "relu"):
        return None
    return "core.attn.TransformerEncoderLayer@1", {
        "d_model": m.self_attn.embed_dim,
        "nhead": m.self_attn.num_heads,
        "dim_feedforward": m.linear1.out_features,
        "dropout": float(m.dropout.p),
        "activation": name,
        "norm_first": bool(m.norm_first),
    }


def _activation(op: str) -> Callable[[nn.Module], Mapped]:
    return lambda m: (op, {})


MODULES: dict[type[nn.Module], Callable[[Any], Mapped | None]] = {
    nn.Linear: _linear,
    nn.Conv1d: _conv,
    nn.Conv2d: _conv,
    nn.ConvTranspose2d: _conv_transpose,
    nn.MaxPool2d: _pool,
    nn.AvgPool2d: _pool,
    nn.AdaptiveAvgPool2d: _adaptive_avg,
    nn.BatchNorm1d: _batchnorm,
    nn.BatchNorm2d: _batchnorm,
    nn.LayerNorm: _layernorm,
    nn.GroupNorm: _groupnorm,
    nn.Embedding: _embedding,
    nn.LSTM: _recurrent,
    nn.GRU: _recurrent,
    nn.RNN: _recurrent,
    nn.TransformerEncoderLayer: _encoder_layer,
    nn.Dropout: lambda m: ("core.nn.Dropout@1", {"p": float(m.p)}),
    nn.ReLU: _activation("core.act.ReLU@1"),
    nn.SiLU: _activation("core.act.SiLU@1"),
    nn.Tanh: _activation("core.act.Tanh@1"),
    nn.Sigmoid: _activation("core.act.Sigmoid@1"),
    nn.GELU: lambda m: ("core.act.GELU@1", {"approximate": m.approximate}),
    nn.LeakyReLU: lambda m: ("core.act.LeakyReLU@1", {"negative_slope": float(m.negative_slope)}),
    nn.Softmax: lambda m: ("core.act.Softmax@1", {"dim": m.dim}) if m.dim is not None else None,
    nn.Flatten: lambda m: ("core.tensor.Flatten@1", {"start_dim": m.start_dim, "end_dim": m.end_dim}),
    nn.Identity: lambda m: (IDENTITY, {}),
}
if hasattr(nn, "RMSNorm"):
    MODULES[nn.RMSNorm] = _rmsnorm


def is_mappable_type(module: nn.Module) -> bool:
    """Whether the module's exact class has a mapping (subclasses may change ``forward``, so they do not)."""
    return type(module) in MODULES


def module_op(module: nn.Module) -> Mapped | None:
    """The component and parameters that rebuild ``module`` exactly, or None (external node)."""
    convert = MODULES.get(type(module))
    return convert(module) if convert is not None else None


_BINARY = {
    "add": "core.math.add@1",
    "__add__": "core.math.add@1",
    "__radd__": "core.math.add@1",
    "__iadd__": "core.math.add@1",
    "mul": "core.math.mul@1",
    "__mul__": "core.math.mul@1",
    "__rmul__": "core.math.mul@1",
    "matmul": "core.math.matmul@1",
    "__matmul__": "core.math.matmul@1",
}
_UNARY = {
    "relu": "core.act.ReLU@1",
    "relu_": "core.act.ReLU@1",
    "gelu": "core.act.GELU@1",
    "silu": "core.act.SiLU@1",
    "tanh": "core.act.Tanh@1",
    "sigmoid": "core.act.Sigmoid@1",
}
PASSTHROUGH = frozenset({"contiguous", "clone", "detach"})


def _arg(args: tuple[Any, ...], kwargs: dict[str, Any], index: int, name: str, default: Any) -> Any:
    if len(args) > index:
        return args[index]
    return kwargs.get(name, default)


def function_op(
    name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    tracked: int,
    tensors: int,
    out_shape: torch.Size | None = None,
) -> Mapped | None:
    """A recorded tensor function as a component: ``tracked`` of its ``tensors`` tensor operands come from the graph.

    Only functions whose every tensor operand is in the graph map (an operand that is a constant, such as a
    position table, has no edge to draw); a product with a Python number is a ``scale``. A view
    to the shape the tensor already has (``out_shape``) is the identity.
    """
    if tracked != tensors:
        return None
    if name in _BINARY and tracked == PAIR and len(args) == PAIR:
        return _BINARY[name], {}
    if tracked != 1:
        if name in ("cat", "concat") and tracked == PAIR:
            return "core.math.concat@1", {"dim": int(_arg(args, kwargs, 1, "dim", 0))}
        return None
    if name in _UNARY and len(args) == 1:
        return _UNARY[name], {"approximate": kwargs["approximate"]} if "approximate" in kwargs else {}
    factor = args[1] if len(args) == PAIR else None
    if name in ("mul", "__mul__", "__rmul__") and isinstance(factor, int | float) and args[0].is_floating_point():
        return "core.math.scale@1", {"factor": float(factor)}
    if name in ("view", "reshape") and not any(isinstance(a, torch.dtype) for a in (*args, *kwargs.values())):
        return (IDENTITY, {}) if out_shape == args[0].shape else None
    if name == "transpose" and len(args) == TRANSPOSE_ARGS:
        order = list(range(args[0].ndim))
        order[args[1]], order[args[2]] = order[args[2]], order[args[1]]
        return "core.tensor.permute@1", {"dims": order}
    if name == "softmax":
        dim = _arg(args, kwargs, 1, "dim", None)
        return ("core.act.Softmax@1", {"dim": int(dim)}) if isinstance(dim, int) else None
    if name == "flatten":
        return "core.tensor.Flatten@1", {
            "start_dim": int(_arg(args, kwargs, 1, "start_dim", 0)),
            "end_dim": int(_arg(args, kwargs, 2, "end_dim", -1)),
        }
    if name == "mean":
        dim = _arg(args, kwargs, 1, "dim", None)
        if isinstance(dim, int):
            return "core.tensor.mean@1", {"dim": dim, "keepdim": bool(_arg(args, kwargs, 2, "keepdim", False))}
        return None
    if name == "dropout":
        return "core.nn.Dropout@1", {"p": float(_arg(args, kwargs, 1, "p", 0.5))}
    if name == "adaptive_avg_pool2d":
        size = _arg(args, kwargs, 1, "output_size", None)
        return ("core.nn.AdaptiveAvgPool2d@1", {"output_size": _int_or_pair(size)}) if size is not None else None
    if name == "__getitem__":
        return _select(args)
    return None


def _select(args: tuple[Any, ...]) -> Mapped | None:
    """``x[:, i]`` or ``x[:, i, :]`` (whole dims around one integer index) as ``select``."""
    if len(args) != PAIR:  # (tensor, index)
        return None
    index = list(args[1]) if isinstance(args[1], tuple) else [args[1]]
    while index and _whole(index[-1]):
        index.pop()
    if not index:  # x[:, :] or x[:, 0:]: the whole tensor
        return IDENTITY, {}
    if not index or not isinstance(index[-1], int) or isinstance(index[-1], bool):
        return None
    if not all(_whole(i) for i in index[:-1]):
        return None
    return "core.tensor.select@1", {"dim": len(index) - 1, "index": index[-1]}


def _whole(item: Any) -> bool:
    return isinstance(item, slice) and item.step in (None, 1) and item.start in (None, 0) and item.stop is None
