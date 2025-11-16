import torch
import torch.nn.functional as F
import tqdm

from model import DiffusionASCIIConfig, DiffusionTransformer


class MaskedDiffusionSchedule:
    """A masked diffusion schedule for discrete diffusion models.

    This class implements a linear masking schedule where the probability of masking
    tokens increases linearly from 0 to 1 over the diffusion timesteps.

    Attributes:
    ----------
    timesteps : int
        The number of diffusion timesteps.
    mask_token_id : int
        The token ID used for masking.
    context_len : int
        The number of context tokens at the beginning that should not be masked.
    mask_probs : torch.Tensor
        Linear schedule of masking probabilities for each timestep.
    """

    def __init__(self, timesteps: int, mask_token_id: int, context_len: int = 0):
        self.timesteps = timesteps
        self.mask_token_id = mask_token_id
        self.context_len = context_len

        # Linear schedule: probability of masking increases linearly from 0 to 1
        self.mask_probs = torch.linspace(1.0 / timesteps, 1.0, timesteps)

    def add_masks(self, x_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Apply masks to the input tensor based on the diffusion timestep.

        Parameters:
        ----------
        x_0 : torch.Tensor
            The original input tensor of shape (batch_size, seq_len).
        t : torch.Tensor
            The diffusion timestep for each sample in the batch.

        Returns:
        -------
        torch.Tensor
            The masked tensor where tokens are replaced with mask_token_id
            according to the masking probability at timestep t.
        """
        batch_size, seq_len = x_0.shape
        device = x_0.device

        # Get masking probability for each sample
        mask_prob = self.mask_probs[t.cpu()].to(device)  # (batch_size,)

        # Create mask
        mask = torch.rand(batch_size, seq_len, device=device) < mask_prob.unsqueeze(1)  # (batch_size, seq_len)

        if self.context_len > 0:
            mask[:, : self.context_len] = False  # Do not mask context tokens (Input)

        x_t = torch.where(mask, self.mask_token_id, x_0)
        return x_t

    def get_mask_prob(self, t: torch.Tensor) -> torch.Tensor:
        """Get the masking probability for a given timestep.

        Parameters:
        ----------
        t : torch.Tensor
            The diffusion timestep.

        Returns:
        -------
        torch.Tensor
            The masking probability at timestep t.
        """
        return self.mask_probs[t].item()


def encode_text(text: str) -> torch.Tensor:
    """Encode text to token tensor.

    Args:
        text: Input text to encode.

    Returns:
        Token tensor with ASCII values capped at 127.
    """
    tokens = torch.tensor([min(ord(c), 127) for c in text], dtype=torch.long)
    return tokens


def decode_tokens(tokens: torch.Tensor) -> str:
    """Decode token tensor to text.

    Args:
        tokens: Token tensor to decode.

    Returns:
        Decoded text string.
    """
    text = "".join([chr(token.item()) for token in tokens])
    return text


def get_data_loader(data_path: str, batch_size: int, seq_len: int, device: str) -> tuple[callable, int]:
    """Create a data loader for text data.

    Args:
        data_path: Path to the text data file.
        batch_size: Batch size for data loading.
        seq_len: Sequence length for each sample.
        device: Device to load the data onto.

    Returns:
        A generator yielding batches of tokens.
    """
    with open(data_path, encoding="utf-8") as f:
        text = f.read()

    # Convert to tokens
    tokens = encode_text(text)

    # Create batches
    num_batches = len(tokens) // (batch_size * seq_len)
    tokens = tokens[: num_batches * batch_size * seq_len]
    tokens = tokens.view(batch_size, -1)

    num_batches_per_epoch = tokens.size(1) // seq_len

    def data_generator():
        while True:
            for i in range(0, num_batches_per_epoch * seq_len, seq_len):
                batch = tokens[:, i : i + seq_len].to(device)
                yield batch

    return data_generator(), num_batches_per_epoch


def train_step(
    model: DiffusionTransformer,
    x_0: torch.Tensor,
    mask_schedule: MaskedDiffusionSchedule,
    optimizer: torch.optim.Optimizer,
) -> torch.Tensor:
    """Perform a single training step.

    Args:
        model: The model to train.
        x_0: Original input tokens of shape (batch_size, seq_len).
        mask_schedule: Schedule for masking tokens.
        optimizer: Optimizer for updating model parameters.

    Returns:
        The training loss value.
    """
    batch_size, _seq_len = x_0.shape
    device = x_0.device

    # Sample random timesteps
    t = torch.randint(0, mask_schedule.timesteps, (batch_size,), device=device)

    # Add masks
    x_t = mask_schedule.add_masks(x_0, t)

    # Predict original tokens
    logits = model(x_t, t)

    # Compute loss
    mask = x_t == mask_schedule.mask_token_id  # Only compute loss on masked tokens (batch_size, seq_len)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), x_0.view(-1), reduction="none")
    loss = (loss.view(batch_size, -1) * mask).sum() / (
        mask.sum() + 1e-8
    )  # Average loss over masked tokens (safe division)

    # Backpropagation
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.detach()


def get_random_context(dataset_tokens: torch.Tensor, context_len: int, batch_size: int = 1) -> torch.Tensor:
    """Get random context tokens from dataset.

    Args:
        dataset_tokens: Full dataset of tokens.
        context_len: Length of context to extract.
        batch_size: Number of context samples to generate, by default 1.

    Returns:
        Random context tokens of shape (batch_size, context_len).
    """
    max_start = dataset_tokens.size(0) - context_len
    start_indices = torch.randint(0, max_start, (batch_size,))
    context_tokens = torch.stack([dataset_tokens[start : start + context_len] for start in start_indices])

    return context_tokens


def train(
    model: DiffusionTransformer,
    data_loader: callable,
    mask_schedule: MaskedDiffusionSchedule,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
    sample_interval: int,
    dataset_tokens: torch.Tensor | None = None,
) -> None:
    """Train the diffusion transformer model.

    Args:
        model: The model to train.
        data_loader: Data loader yielding batches of tokens.
        mask_schedule: Schedule for masking tokens.
        optimizer: Optimizer for updating model parameters.
        num_steps: Total number of training steps.
        sample_interval: Interval for generating samples during training.
        dataset_tokens: Full dataset tokens for context sampling, by default None.
    """
    model.train()
    prog_bar = tqdm.tqdm(range(num_steps), desc="Training", unit="step")
    for step in prog_bar:
        # Get batch
        x_0 = next(data_loader)  # (batch_size, seq_len)

        # Training step
        loss = train_step(model, x_0, mask_schedule, optimizer)

        # Update progress bar every 20 steps
        if (step + 1) % 20 == 0:
            prog_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Sample generation
        if (step + 1) % sample_interval == 0:
            model.eval()
            with torch.no_grad():
                context_tokens = None
                if model.config.context_len > 0 and dataset_tokens is not None:
                    context_tokens = get_random_context(dataset_tokens, model.config.context_len)
                samples = model.sample(
                    batch_size=1,
                    seq_len=model.config.seq_len,
                    context_tokens=context_tokens,
                    method="confidence",
                    confidence_threshold=0.95,
                )

                # Decode samples
                text = decode_tokens(samples[0])
                prog_bar.write(f"\nSampled Text at step {step + 1}:")
                prog_bar.write(text)
                prog_bar.write("--- End sample ---\n")
            model.train()


def main() -> None:
    """Main training function for the diffusion transformer model."""
    # Hyperparameters
    batch_size = 64
    max_iters = 20000
    eval_interval = 500
    learning_rate = 1e-4

    config = DiffusionASCIIConfig()
    print("Model Configuration:")
    print(f"  seq_len: {config.seq_len}")
    print(f"  vocab_size: {config.vocab_size}")
    print(f"  mask_token_id: {config.mask_token_id}")
    print(f"  n_layer: {config.n_layer}")
    print(f"  n_head: {config.n_head}")
    print(f"  n_embd: {config.n_embd}")
    print(f"  diffusion_steps: {config.diffusion_steps}")

    # Device
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    # Model
    model = DiffusionTransformer(config).to(device)
    model.init_weights()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params}")

    # Masked diffusion schedule
    mask_schedule = MaskedDiffusionSchedule(
        timesteps=config.diffusion_steps,
        mask_token_id=config.mask_token_id,
        context_len=config.context_len,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)

    # Data loader
    data_path = "data/tiny_shakespeare.txt"
    data_loader, num_batches_per_epoch = get_data_loader(data_path, batch_size, config.seq_len, device)

    # Load dataset tokens for context sampling
    dataset_tokens = None
    if config.context_len > 0:
        with open(data_path, encoding="utf-8") as f:
            text = f.read()
        dataset_tokens = encode_text(text)

    # Train
    print("Starting training...")
    train(
        model,
        data_loader,
        mask_schedule,
        optimizer,
        num_steps=max_iters,
        sample_interval=eval_interval,
        dataset_tokens=dataset_tokens,
    )

    # Report total effective epochs seen during training
    total_epochs = max_iters / num_batches_per_epoch
    print(f"Total effective epochs over data: {total_epochs:.2f}")

    # Save model
    import os

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/diffusion_transformer.pth")
    print("Model saved to checkpoints/diffusion_transformer.pth")


if __name__ == "__main__":
    main()
