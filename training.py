import os

import torch
from torch.amp.grad_scaler import GradScaler
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
import tqdm

from model import DiffusionASCIIConfig, DiffusionTransformer


def get_parameter_groups(model: DiffusionTransformer, weight_decay: float) -> list[dict]:
    """Create parameter groups with proper weight decay configuration.

    Weight decay should not be applied to:
    - Embedding weights (they are lookup tables, not learned transformations)
    - Normalization layer parameters (scale/shift should not be regularized)
    - Bias terms (conventionally excluded from weight decay)

    Args:
        model: The model to get parameters from.
        weight_decay: Weight decay value for parameters that should be regularized.

    Returns:
        List of parameter group dictionaries for the optimizer.
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Exclude embeddings, normalization layers, and biases from weight decay
        if "emb" in name or "norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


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


class TextDataset(Dataset):
    """Dataset for text data."""

    def __init__(self, text: str, seq_len: int):
        self.tokens = encode_text(text)
        self.seq_len = seq_len
        # Calculate number of samples
        self.n_samples = len(self.tokens) // seq_len
        # Truncate to fit
        self.tokens = self.tokens[: self.n_samples * seq_len]
        self.tokens = self.tokens.view(-1, seq_len)

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return self.n_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Get a sample from the dataset."""
        return self.tokens[idx]


def create_dataloaders(
    data_path: str, batch_size: int, seq_len: int, val_split: float = 0.1
) -> tuple[DataLoader, DataLoader, torch.Tensor]:
    """Create train and validation dataloaders.

    Args:
        data_path: Path to the text data file.
        batch_size: Batch size for data loading.
        seq_len: Sequence length for each sample.
        val_split: Fraction of data to use for validation.

    Returns:
        Tuple of (train_loader, val_loader, full_dataset_tokens).
    """
    with open(data_path, encoding="utf-8") as f:
        text = f.read()

    dataset = TextDataset(text, seq_len)

    # Split into train and val
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    num_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, dataset.tokens.view(-1)


@torch.inference_mode()
def evaluate(
    model: DiffusionTransformer,
    data_loader: DataLoader,
    mask_schedule: MaskedDiffusionSchedule,
    device: torch.device,
) -> float:
    """Evaluate the model on the validation set.

    Args:
        model: The model to evaluate.
        data_loader: Validation data loader.
        mask_schedule: Schedule for masking tokens.
        device: Device to run evaluation on.

    Returns:
        Average loss on the validation set.
    """
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for x_0 in data_loader:
        x_0 = x_0.to(device)
        batch_size, _ = x_0.shape

        # Sample random timesteps
        t = torch.randint(0, mask_schedule.timesteps, (batch_size,), device=device)

        # Add masks
        x_t = mask_schedule.add_masks(x_0, t)

        # Predict
        logits = model(x_t, t)

        # Compute loss
        mask = x_t == mask_schedule.mask_token_id
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), x_0.view(-1), reduction="none")
        loss = (loss.view(batch_size, -1) * mask).sum() / (mask.sum() + 1e-8)

        total_loss += loss.item()
        total_batches += 1

    model.train()
    return total_loss / total_batches if total_batches > 0 else 0.0


def train_step(
    model: DiffusionTransformer,
    x_0: torch.Tensor,
    mask_schedule: MaskedDiffusionSchedule,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> torch.Tensor:
    """Perform a single training step.

    Args:
        model: The model to train.
        x_0: Original input tokens of shape (batch_size, seq_len).
        mask_schedule: Schedule for masking tokens.
        optimizer: Optimizer for updating model parameters.
        scaler: Gradient scaler for mixed precision training.

    Returns:
        The training loss value.
    """
    batch_size, _seq_len = x_0.shape
    device = x_0.device

    # Sample random timesteps
    t = torch.randint(0, mask_schedule.timesteps, (batch_size,), device=device)

    # Add masks
    x_t = mask_schedule.add_masks(x_0, t)

    # Mixed precision context
    use_amp = scaler is not None
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    # Predict original tokens
    with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
        logits = model(x_t, t)

        # Compute loss
        mask = x_t == mask_schedule.mask_token_id  # Only compute loss on masked tokens (batch_size, seq_len)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), x_0.view(-1), reduction="none")
        loss = (loss.view(batch_size, -1) * mask).sum() / (
            mask.sum() + 1e-8
        )  # Average loss over masked tokens (safe division)

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)

    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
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
    train_loader: DataLoader,
    val_loader: DataLoader,
    mask_schedule: MaskedDiffusionSchedule,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
    sample_interval: int,
    dataset_tokens: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> None:
    """Train the diffusion transformer model.

    Args:
        model: The model to train.
        train_loader: Data loader yielding batches of tokens.
        val_loader: Validation data loader.
        mask_schedule: Schedule for masking tokens.
        optimizer: Optimizer for updating model parameters.
        num_steps: Total number of training steps.
        sample_interval: Interval for generating samples during training.
        dataset_tokens: Full dataset tokens for context sampling, by default None.
        device: Device to run training on.
    """
    if device is None:
        device = torch.device("cpu")

    # For mixed precision training
    scaler = GradScaler(device="cuda", enabled=(device.type == "cuda"))

    model.train()
    prog_bar = tqdm.tqdm(range(num_steps), desc="Training", unit="step")

    train_iter = iter(train_loader)

    for step in prog_bar:
        # Get batch
        try:
            x_0 = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x_0 = next(train_iter)

        x_0 = x_0.to(device)

        # Training step
        loss = train_step(model, x_0, mask_schedule, optimizer, scaler)

        # Update progress bar every 20 steps
        if (step + 1) % 20 == 0:
            prog_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Validation and Sample generation
        if (step + 1) % sample_interval == 0:
            val_loss = evaluate(model, val_loader, mask_schedule, device)
            prog_bar.write(f"Step {step + 1}: Validation Loss: {val_loss:.4f}")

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
    # Enable TF32 for faster matrix multiplications on Ampere+ GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Set seed for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Hyperparameters
    batch_size = 128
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

    # Compile model if available (PyTorch 2.0+)
    if hasattr(torch, "compile"):
        print("Compiling model...")
        model = torch.compile(model)

    model.init_weights()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params}")

    # Masked diffusion schedule
    mask_schedule = MaskedDiffusionSchedule(
        timesteps=config.diffusion_steps,
        mask_token_id=config.mask_token_id,
        context_len=config.context_len,
    )

    # Optimizer with proper weight decay groups
    weight_decay = 1e-2
    param_groups = get_parameter_groups(model, weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=learning_rate)

    # Data loader
    data_path = "data/tiny_shakespeare.txt"
    train_loader, val_loader, dataset_tokens = create_dataloaders(data_path, batch_size, config.seq_len)

    # Train
    print("Starting training...")
    train(
        model,
        train_loader,
        val_loader,
        mask_schedule,
        optimizer,
        num_steps=max_iters,
        sample_interval=eval_interval,
        dataset_tokens=dataset_tokens,
        device=device,
    )

    # Save model
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/diffusion_transformer.pth")
    print("Model saved to checkpoints/diffusion_transformer.pth")


if __name__ == "__main__":
    main()
