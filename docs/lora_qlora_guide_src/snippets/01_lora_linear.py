import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear and adds a trainable low-rank update.

    y = x W0^T + b + (alpha / r) * dropout(x) A^T B^T
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16,
                 dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)          # freeze W0
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.r, self.alpha = r, alpha
        self.scaling = alpha / r                         # s = alpha / r
        d_out, d_in = base.out_features, base.in_features

        # A: (r x k) random,  B: (d x r) zeros  ->  B @ A == 0 at step 0
        self.lora_A = nn.Parameter(torch.empty(r, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x):
        y = self.base(x)                                 # frozen path
        if not self.merged:
            # never materialise the d x k matrix: (x A^T) B^T costs O(r(d+k))
            y = y + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return y

    @torch.no_grad()
    def merge(self):
        """Fold the adapter into W0 -> zero extra inference latency."""
        if not self.merged:
            self.base.weight += (self.lora_B @ self.lora_A) * self.scaling
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= (self.lora_B @ self.lora_A) * self.scaling
            self.merged = False
