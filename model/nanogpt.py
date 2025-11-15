import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionASCIIConfig:
    """Configuration class for the ASCII diffusion model.

    Attributes:
        seq_len: Maximum sequence length (default: 1024).
        vocab_size: Size of the vocabulary, ASCII characters 0-127 (default: 128).
        mask_token_id: Token ID used for masking (default: 0).
        n_layer: Number of transformer layers (default: 6).
        n_head: Number of attention heads (default: 6).
        n_embd: Embedding dimension (default: 384).
        diffusion_steps: Number of diffusion steps (default: 128).
    """

    seq_len: int = 1024
    vocab_size: int = 128  # ASCII characters, 0-127
    mask_token_id: int = 0  # The [MASK] token ID
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    diffusion_steps: int = 128


class MLP(nn.Module):
    """Multi-layer perceptron module with GELU activation.

    Args:
        config: Configuration object containing model hyperparameters.
    """

    def __init__(self, config: DiffusionASCIIConfig):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the MLP.

        Args:
            x: Input tensor of shape (batch_size, seq_len, n_embd).

        Returns:
            Output tensor of shape (batch_size, seq_len, n_embd).
        """
        x = self.fc(x)
        x = F.gelu(x)
        x = self.proj(x)
        return x
