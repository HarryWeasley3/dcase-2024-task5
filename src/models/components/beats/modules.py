import math
from typing import Callable, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class GradMultiply(torch.autograd.Function):
    """Gradient scaling operation used in BEATs for layer-wise decay.

    Forward: identity.
    Backward: scales gradients by `scale`.
    """

    @staticmethod
    def forward(ctx, x: Tensor, scale: float) -> Tensor:
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        return grad_output * ctx.scale, None


class SamePad(nn.Module):
    """Placeholder for fairseq-style SamePad used in BEATs positional conv.

    In the original implementation this can be used to ensure exact "same"
    padding behaviour. Since we already set padding in the conv layer, this
    becomes a no-op for our purposes.
    """

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C, T_out)
        # In BEATs, padding is set to kernel_size // 2 with stride=1.
        # For odd kernel_size, T_out == T_in; for even, T_out == T_in + 1.
        # To emulate "same" padding, we crop one element at the end when needed.
        if self.kernel_size % 2 == 0 and x.size(-1) % 2 == 1:
            x = x[..., :-1]
        return x


def get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    """Return an activation function given a string."""
    activation = activation.lower()
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation in ("swish", "silu"):
        return F.silu
    if activation == "tanh":
        return torch.tanh
    if activation == "sigmoid":
        return torch.sigmoid
    raise RuntimeError(f"Unsupported activation function: {activation}")


class GLU_Linear(nn.Module):
    """Gated Linear Unit used in BEATs FFN when activation == 'glu'."""

    def __init__(self, in_features: int, out_features: int, activation: str = "swish"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fc = nn.Linear(in_features, 2 * out_features)
        self.activation = get_activation_fn(activation)

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., in_features)
        x_proj = self.fc(x)
        x_act, x_gate = x_proj.chunk(2, dim=-1)
        return self.activation(x_act) * torch.sigmoid(x_gate)


def quant_noise(module: nn.Module, q_noise: float, qn_block_size: int) -> nn.Module:
    """Stub for quant_noise used in BEATs.

    For our purposes we ignore quantization noise and simply return the module.
    """
    del q_noise, qn_block_size
    return module

