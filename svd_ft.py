import torch
import torch.nn as nn
from typing import Iterable, Optional, Tuple

class SVFLinear(nn.Module):
    """
    Drop-in for nn.Linear that freezes U, V from SVD(W) and learns only
    a per-singular-value scale z = 1 + alpha.
    Forward computes: y = x @ Vh^T @ diag(s * z) @ U^T (+ bias)
    """
    def __init__(self, base_linear: nn.Linear, k: Optional[int] = None):
        super().__init__()
        W = base_linear.weight.detach().clone()          # [out, in]
        U, s, Vh = torch.linalg.svd(W, full_matrices=False)  # U:[out,r], s:[r], Vh:[r,in]
        if k is not None:
            U, s, Vh = U[:, :k], s[:k], Vh[:k, :]

        # Freeze SVD parts
        self.U  = nn.Parameter(U, requires_grad=False)
        self.s  = nn.Parameter(s, requires_grad=False)
        self.Vh = nn.Parameter(Vh, requires_grad=False)

        # Learnable scale in singular space: z = 1 + alpha
        self.alpha = nn.Parameter(torch.zeros_like(s))

        # Bias (optional trainable)
        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in]
        h = x @ self.Vh.transpose(-1, -2)     # [..., r]
        z = 1.0 + self.alpha                  # [r]
        h = h * (self.s * z)                  # scale each singular component
        y = h @ self.U.transpose(-1, -2)      # [..., out]
        if self.bias is not None:
            y = y + self.bias
        return y


"""
Helper functions
"""

def replace_with_svf(module: nn.Module,
                     names: Iterable[str] = ("proj", "fc1", "fc2"),
                     k: Optional[int] = None) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name in names:
            setattr(module, name, SVFLinear(child, k=k))
        else:
            replace_with_svf(child, names, k)


def collect_svf_params(module: nn.Module, train_bias: bool = True) -> Tuple[list, list]:
    svf_params, svf_modules = [], []
    for m in module.modules():
        if isinstance(m, SVFLinear):
            m.alpha.requires_grad_(True)
            svf_params.append(m.alpha)
            if train_bias and (m.bias is not None):
                m.bias.requires_grad_(True)
                svf_params.append(m.bias)
            svf_modules.append(m)
    return svf_params, svf_modules


def freeze_all_params(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


def svf_l2_regularizer(module: nn.Module, lamb: float = 1e-4) -> torch.Tensor:
    """
    L2 penalty on alpha so z = 1 + alpha stays near 1 (prevents drift from base model).
    """
    # find a device from any param or buffer
    try:
        dev = next(module.parameters()).device
    except StopIteration:
        dev = torch.device("cpu")
    reg = torch.zeros((), device=dev)
    for m in module.modules():
        if isinstance(m, SVFLinear):
            reg = reg + (m.alpha ** 2).sum()
    return lamb * reg
