"""Reusable custom layers 
"""

import torch
import torch.nn as nn


class CustomDropout(nn.Module):
    """Custom Dropout layer.
    """

    def __init__(self, p: float = 0.5):
        
        """
        Initialize the CustomDropout layer.

        Args:
            p: Dropout probability.
        """
        #check again
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the CustomDropout layer.

        Args:
            x: Input tensor for shape [B, C, H, W].

        Returns:
            Output tensor.
        """
        # TODO: implement dropout.
        if not self.training or self.p == 0.0:
            return x
        
        temp = torch.rand_like(x) > self.p
        mask = temp.to(x.dtype)
        out = x * mask
        out = out/ (1.0 - self.p)

        return out
