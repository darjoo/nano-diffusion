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


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Helper function to rotate the last dimension of the tensor by half.

    Args:
        x: Input tensor of shape (..., head_dim).

    Returns:
        Rotated tensor of the same shape as input.
    """
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.cat((-x2, x1), dim=-1).reshape_as(x)


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int) -> torch.Tensor:
    """Apply rotary positional embeddings to the input tensor.

    Args:
        x: Input tensor of shape (..., seq_len, head_dim).
        cos: Cosine positional embeddings of shape (seq_len, head_dim).
        sin: Sine positional embeddings of shape (seq_len, head_dim).
        rot_dim: Dimension up to which to apply rotary embeddings.

    Returns:
        Tensor with rotary positional embeddings applied.
    """
    x_rot = x[..., :rot_dim]
    cos = cos[..., :rot_dim]
    sin = sin[..., :rot_dim]

    x_pass = x[..., rot_dim:]

    x_rot = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat((x_rot, x_pass), dim=-1)


class BidirectionalSelfAttention(nn.Module):
    """Bidirectional self-attention module with rotary positional embeddings.

    This module implements multi-head self-attention without causal masking,
    allowing tokens to attend to all positions in the sequence. Uses rotary
    positional embeddings (RoPE) for position-aware attention.

    Args:
        config: Configuration object containing model hyperparameters.

    Attributes:
        n_head: Number of attention heads.
        n_embd: Embedding dimension.
        head_dim: Dimension of each attention head.
        query: Linear layer for query projection.
        key: Linear layer for key projection.
        value: Linear layer for value projection.
        proj: Linear layer for output projection.
    """

    def __init__(self, config: DiffusionASCIIConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd

        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"Embedding dimension ({self.n_embd}) must be divisible by number of heads ({self.n_head})"
            )
        self.head_dim = self.n_embd // self.n_head

        self.query = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.key = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.value = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor, cos_sin: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Forward pass through bidirectional self-attention.

        Args:
            x: Input tensor of shape (batch_size, seq_len, n_embd).
            cos_sin: Tuple of (cos, sin) tensors for rotary positional embeddings,
                each of shape (seq_len, head_dim).

        Returns:
            Output tensor of shape (batch_size, seq_len, n_embd) after attention
            and projection.
        """
        batch, seq_len, _ = x.size()

        # Compute Q, K, V
        q = self.query(x).view(batch, seq_len, self.n_head, self.head_dim)
        k = self.key(x).view(batch, seq_len, self.n_head, self.head_dim)
        v = self.value(x).view(batch, seq_len, self.n_head, self.head_dim)

        # Apply RoPE
        cos, sin = cos_sin
        q, k = apply_rotary_pos_emb(q, cos, sin, self.head_dim), apply_rotary_pos_emb(k, cos, sin, self.head_dim)

        q, k, v = (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))  # (batch, n_head, seq_len, head_dim)

        # Bidirectional attention - no causal masking
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)

        # Reshape the heads back to (batch, seq_len, n_embd)
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, self.n_embd)
        y = self.proj(y)
        return y
