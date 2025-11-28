from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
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

    seq_len: int = 256
    vocab_size: int = 128  # ASCII characters, 0-127
    mask_token_id: int = 0  # The [MASK] token ID
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    diffusion_steps: int = 128
    context_len: int = 16  # Number of context tokens that are never masked


@dataclass
class DiffusionGPT4Config:
    """Configuration class for the GPT-4 diffusion model.

    Attributes:
        seq_len: Maximum sequence length (default: 2048).
        vocab_size: Size of the vocabulary (default: 100278, extended for mask token).
        mask_token_id: Token ID used for masking (default: 100277).
        n_layer: Number of transformer layers (default: 24).
        n_head: Number of attention heads (default: 16).
        n_embd: Embedding dimension (default: 1024).
        diffusion_steps: Number of diffusion steps (default: 256).
    """

    seq_len: int = 2048
    vocab_size: int = 100278  # GPT-4 tokenizer vocab size + 1 for mask token
    mask_token_id: int = 100277  # The [MASK] token ID
    n_layer: int = 24
    n_head: int = 16
    n_embd: int = 1024
    diffusion_steps: int = 256


class MLP(nn.Module):
    """Multi-layer perceptron module with Squared ReLU activation.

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

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Helper function to rotate the last dimension of the tensor by half.

        Args:
            x: Input tensor of shape (..., head_dim).

        Returns:
            Rotated tensor of the same shape as input.
        """
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).reshape(x.shape)

    def _apply_rotary_pos_emb(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int
    ) -> torch.Tensor:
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
        x_pass = x[..., rot_dim:]

        cos = cos[..., :rot_dim]
        sin = sin[..., :rot_dim]

        x_rotated = x_rot * cos + self._rotate_half(x_rot) * sin
        return torch.cat((x_rotated, x_pass), dim=-1)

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
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        q = q.view(batch, seq_len, self.n_head, self.head_dim)
        k = k.view(batch, seq_len, self.n_head, self.head_dim)
        v = v.view(batch, seq_len, self.n_head, self.head_dim)

        # Apply RoPE
        cos, sin = cos_sin
        q, k = (
            self._apply_rotary_pos_emb(q, cos, sin, self.head_dim),
            self._apply_rotary_pos_emb(k, cos, sin, self.head_dim),
        )

        q, k, v = (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))  # (batch, n_head, seq_len, head_dim)

        # Bidirectional attention - no causal masking
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)

        # Reshape the heads back to (batch, seq_len, n_embd)
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, self.n_embd)
        y = self.proj(y)
        return y


class Block(nn.Module):
    """Transformer block with bidirectional self-attention and MLP.

    This module combines a bidirectional self-attention layer with a
    multi-layer perceptron, using residual connections for both.

    Args:
        config: Configuration object containing model hyperparameters.

    Attributes:
        attn: Bidirectional self-attention module.
        mlp: Multi-layer perceptron module.
    """

    def __init__(self, config: DiffusionASCIIConfig):
        super().__init__()
        self.ln1 = nn.RMSNorm(config.n_embd, eps=1e-6)
        self.attn = BidirectionalSelfAttention(config)
        self.ln2 = nn.RMSNorm(config.n_embd, eps=1e-6)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, cos_sin: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Forward pass through the transformer block.

        Args:
            x: Input tensor of shape (batch_size, seq_len, n_embd).
            cos_sin: Tuple of (cos, sin) tensors for rotary positional embeddings,
                each of shape (seq_len, head_dim).

        Returns:
            Output tensor of shape (batch_size, seq_len, n_embd) after applying
            attention and MLP with residual connections.
        """
        x = x + self.attn(self.ln1(x), cos_sin)
        x = x + self.mlp(self.ln2(x))
        return x


class DiffusionTransformer(nn.Module):
    """A transformer model for diffusion-based text generation.

    This model combines token embeddings with diffusion time step embeddings
    to generate text through a denoising diffusion process.

    Attributes:
        config (DiffusionASCIIConfig): Configuration object containing model hyperparameters.
        token_emb (nn.Embedding): Embedding layer for input tokens.
        time_emb (nn.Embedding): Embedding layer for diffusion time steps.
        blocks (nn.ModuleList): List of transformer blocks.
        lm_head (nn.Linear): Output linear layer for token prediction.
    """

    def __init__(self, config: DiffusionASCIIConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.time_emb = nn.Embedding(config.diffusion_steps, config.n_embd)
        self.time_norm = nn.RMSNorm(config.n_embd, eps=1e-6)
        self.block_norm = nn.RMSNorm(config.n_embd, eps=1e-6)

        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Rotary positional embeddings
        self.rot_seq_len = config.seq_len * 2
        head_dim = config.n_embd // config.n_head
        cos, sin = self._compute_rotary_pos_cache(self.rot_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def init_weights(self):
        """Initialize weights for the entire model.

        Applies standard weight initialization to all modules, then zeros out
        the lm_head weights and the projection layers in attention and MLP blocks.
        """
        self.apply(self._init_weights)

        # Intialize lm_head weights to zero
        self.lm_head.weight.data.zero_()

        # Initialize attention and mlp layers in blocks to zero
        # Helps stabilize training at the beginning for diffusion models
        for block in self.blocks:
            block.attn.proj.weight.data.zero_()
            block.mlp.proj.weight.data.zero_()

    def _init_weights(self, module: nn.Module):
        """Initialize weights of the model.

        Args:
            module: The module to initialize.
        """
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)

    def _compute_rotary_pos_cache(
        self, seq_len: int, head_dim: int, base: int = 10000
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.get_device()

        half_dim = head_dim // 2
        channel_range = torch.arange(0, half_dim, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / half_dim))
        positions = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(positions, inv_freq)  # (seq_len, half_dim)

        cos = freqs.cos()
        sin = freqs.sin()

        cos = torch.stack((cos, cos), dim=-1).reshape(seq_len, head_dim)
        sin = torch.stack((sin, sin), dim=-1).reshape(seq_len, head_dim)

        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]

        return cos, sin

    def get_device(self) -> torch.device:
        """Get the device on which the model's parameters are located.

        Returns:
            The device of the model's parameters.
        """
        return self.token_emb.weight.device

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Forward pass through the diffusion transformer.

        Args:
            x_t: Noisy token tensor at diffusion step t, of shape (batch_size, seq_len).
            t: Diffusion time step tensor of shape (batch_size,).

        Returns:
            Logits tensor of shape (batch_size, seq_len, vocab_size) predicting
            the clean tokens.
        """
        _, seq_len = x_t.size()  # (batch_size, seq_len)

        # Embed tokens and time steps
        x = self.token_emb(x_t)  # (batch_size, seq_len, n_embd)
        t_emb = self.time_emb(t)  # (batch_size, n_embd)

        # Add time embeddings to token embeddings
        x = x + t_emb.unsqueeze(1)  # (batch_size, seq_len, n_embd)
        x = self.time_norm(x)

        # Prepare rotary positional embeddings
        cos_sin = (self.cos[:, :seq_len], self.sin[:, :seq_len])

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x, cos_sin)
        x = self.block_norm(x)

        # Output logits
        logits = self.lm_head(x)  # (batch_size, seq_len, vocab_size)
        return logits

    @torch.inference_mode()
    def sample_topk(
        self,
        batch_size: int,
        seq_len: int,
        k: int = 10,
        num_steps: int | None = None,
        temperature: float = 1.0,
        context_tokens: torch.Tensor = None,
    ) -> torch.Tensor:
        """Generate sequences using top-k confidence sampling.

        Args:
            batch_size: Number of sequences to generate.
            seq_len: Length of each sequence.
            k: Number of top-confidence positions to unmask per step, by default 10.
            num_steps: Number of sampling steps, defaults to seq_len if None.
            temperature: Sampling temperature, by default 1.0.
            context_tokens: Context tokens to condition generation, by default None.

        Returns:
            Generated token sequences of shape (batch_size, seq_len).
        """
        device = self.get_device()
        if num_steps is None:
            num_steps = seq_len  # Maximum steps

        # Initialize with all masked tokens
        x = torch.full((batch_size, seq_len), self.config.mask_token_id, dtype=torch.long, device=device)

        # Context tokens provided
        if context_tokens is not None:
            context_len = context_tokens.size(1)
            x[:, :context_len] = context_tokens.to(device)

        # Track masked positions
        masked_positions = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)

        if context_tokens is not None:
            masked_positions[:, :context_len] = False  # Do not sample context tokens

        # Decode tokens step by step
        for step in range(num_steps):
            # Check if all tokens are unmasked
            if not masked_positions.any():
                break

            # Create timestep (use step as proxy for timestep)
            t_batch = torch.full((batch_size,), step, dtype=torch.long, device=device)
            t_batch = torch.clamp(t_batch, 0, max=self.config.diffusion_steps - 1)

            # Predict logits
            logits = self.forward(x, t_batch)  # (batch_size, seq_len, vocab_size)

            # Get confidence scores (max probability for each position)
            probs = F.softmax(logits / temperature, dim=-1)  # (batch_size, seq_len, vocab_size)
            confidences, predicted_tokens = torch.max(probs, dim=-1)  # (batch_size, seq_len)

            # Ignore already unmasked positions
            confidences = confidences.masked_fill(~masked_positions, -float("inf"))

            # Select top-k positions to unmask
            k_actual = min(k, masked_positions.sum(dim=1).max().item())
            if k_actual == 0:
                break
            _, topk_indices = torch.topk(confidences, k_actual, dim=1)

            # Vectorized update: gather predicted tokens at topk positions and scatter into x
            topk_predictions = predicted_tokens.gather(1, topk_indices)
            x.scatter_(1, topk_indices, topk_predictions)

            # Update masked positions: set topk positions to False
            masked_positions.scatter_(1, topk_indices, False)

        return x

    def _confidence_sampling_step(
        self,
        x: torch.Tensor,
        masked_positions: torch.Tensor,
        step: int,
        temperature: float,
        confidence_threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Perform a single step of confidence-based sampling.

        Args:
            x: Current token tensor of shape (batch_size, seq_len).
            masked_positions: Boolean mask of shape (batch_size, seq_len) indicating masked positions.
            step: Current sampling step.
            temperature: Sampling temperature.
            confidence_threshold: Confidence threshold for unmasking.

        Returns:
            Tuple of (updated tokens, updated masked_positions).
        """
        device = self.get_device()
        batch_size = x.size(0)

        # Create timestep
        t_batch = torch.full((batch_size,), step, dtype=torch.long, device=device)
        t_batch = torch.clamp(t_batch, 0, max=self.config.diffusion_steps - 1)

        # Predict logits
        logits = self.forward(x, t_batch)  # (batch_size, seq_len, vocab_size)

        # Get confidence scores (max probability for each position)
        probs = F.softmax(logits / temperature, dim=-1)  # (batch_size, seq_len, vocab_size)
        confidences, predicted_tokens = torch.max(probs, dim=-1)  # (batch_size, seq_len)

        # Select positions above confidence threshold
        selected_positions = (confidences >= confidence_threshold) & masked_positions

        # Vectorized fallback: for batches with no positions above threshold,
        # select the highest confidence masked position
        no_selection = masked_positions.any(dim=1) & ~selected_positions.any(dim=1)  # (batch_size,)
        if no_selection.any():
            # Mask out non-masked positions for finding the best masked position
            masked_confidences = confidences.clone()
            masked_confidences[~masked_positions] = -float("inf")
            # Find best position per batch
            best_indices = masked_confidences.argmax(dim=1)  # (batch_size,)
            # Only update for batches that need fallback
            fallback_mask = no_selection.unsqueeze(1) & (
                torch.arange(x.size(1), device=device).unsqueeze(0) == best_indices.unsqueeze(1)
            )
            selected_positions = selected_positions | fallback_mask

        # Update positions above threshold (vectorized)
        x = torch.where(selected_positions, predicted_tokens, x)
        masked_positions = masked_positions & ~selected_positions

        return x, masked_positions

    @torch.inference_mode()
    def sample_confidence(
        self,
        batch_size: int,
        seq_len: int,
        num_steps: int | None = None,
        temperature: float = 1.0,
        context_tokens: torch.Tensor = None,
        confidence_threshold: float = 0.95,
    ) -> torch.Tensor:
        """Generate sequences using confidence threshold sampling.

        Args:
            batch_size: Number of sequences to generate.
            seq_len: Length of each sequence.
            num_steps: Number of sampling steps, defaults to seq_len if None.
            temperature: Sampling temperature, by default 1.0.
            context_tokens: Context tokens to condition generation, by default None.
            confidence_threshold: Confidence threshold for unmasking, by default 0.95.

        Returns:
            Generated token sequences of shape (batch_size, seq_len).
        """
        device = self.get_device()
        if num_steps is None:
            num_steps = seq_len  # Maximum steps

        # Initialize with all masked tokens
        x = torch.full((batch_size, seq_len), self.config.mask_token_id, dtype=torch.long, device=device)

        # Context tokens provided
        if context_tokens is not None:
            context_len = context_tokens.size(1)
            x[:, :context_len] = context_tokens.to(device)

        # Track masked positions
        masked_positions = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)

        if context_tokens is not None:
            masked_positions[:, :context_len] = False  # Do not sample context tokens

        # Decode tokens step by step
        for step in range(num_steps):
            # Check if all tokens are unmasked
            if not masked_positions.any():
                break

            x, masked_positions = self._confidence_sampling_step(
                x, masked_positions, step, temperature, confidence_threshold
            )

        return x

    @torch.inference_mode()
    def sample(
        self,
        batch_size: int,
        seq_len: int,
        num_steps: int | None = None,
        temperature: float = 1.0,
        context_tokens: torch.Tensor | None = None,
        method: str = "confidence",
        k=None,
        confidence_threshold: float = 0.95,
    ) -> torch.Tensor:
        """Generate sequences using specified sampling method.

        Args:
            batch_size: Number of sequences to generate.
            seq_len: Length of each sequence.
            num_steps: Number of sampling steps.
            temperature: Sampling temperature, by default 1.0.
            context_tokens: Context tokens to condition generation, by default None.
            method: Sampling method ("topk" or "confidence"), by default "confidence".
            k: Number of top positions to unmask per step (for topk method), by default None.
            confidence_threshold: Confidence threshold for unmasking (for confidence method), by default 0.95.

        Returns:
            Generated token sequences of shape (batch_size, seq_len).

        Raises:
            ValueError: If method is not "topk" or "confidence".
        """
        if method == "topk":
            if k is None:
                k = max(1, seq_len // 10)  # Default to decode top 10% tokens
            return self.sample_topk(
                batch_size=batch_size,
                seq_len=seq_len,
                k=k,
                num_steps=num_steps,
                temperature=temperature,
                context_tokens=context_tokens,
            )
        elif method == "confidence":
            return self.sample_confidence(
                batch_size,
                seq_len,
                num_steps,
                temperature,
                context_tokens,
                confidence_threshold,
            )
        else:
            raise ValueError(f"Unknown sampling method: {method}")
