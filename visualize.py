"""Visual of the diffusion sampling process.

Iterates through each denoising step, showing masks and intermediate results.
"""

import argparse

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
import torch

from model import DiffusionASCIIConfig, DiffusionTransformer
from training import decode_tokens, encode_text


def load_model(checkpoint_path: str, device: torch.device) -> DiffusionTransformer:
    """Load a trained diffusion model from a checkpoint.

    Args:
        checkpoint_path: Path to the model checkpoint file.
        device: Device to load the model onto.

    Returns:
        Loaded diffusion transformer model in evaluation mode.
    """
    config = DiffusionASCIIConfig()
    model = DiffusionTransformer(config).to(device)

    state_dict = torch.load(checkpoint_path, map_location=device)

    # Compile model if available (PyTorch 2.0+)
    if hasattr(torch, "compile"):
        model = torch.compile(model)
    else:
        # If not compiled remove _orig_mod prefix
        unwanted_prefix = "_orig_mod."
        for k, _ in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)

    model.load_state_dict(state_dict)

    model.eval()
    return model


def load_initial_context(data_path: str, context_len: int) -> torch.Tensor:
    """Load initial context tokens from a text file.

    Args:
        data_path: Path to the text data file.
        context_len: Length of context to extract from the file.

    Returns:
        Encoded context tokens.
    """
    with open(data_path, encoding="utf-8") as f:
        text = f.read()[:context_len]
    tokens = encode_text(text)
    return tokens


def generate_with_visualization(
    model: DiffusionTransformer,
    num_blocks: int = 5,
    temperature: float = 1.0,
    dataset_tokens: torch.Tensor | None = None,
    confidence_threshold: float = 0.95,
) -> None:
    """Generate samples and visualize each denoising step in real-time.

    Args:
        model: The trained diffusion model
        num_blocks: Number of blocks to generate
        temperature: Sampling temperature
        dataset_tokens: Dataset tokens for initial context (if context_len > 0)
        confidence_threshold: Confidence threshold for decoding
    """
    device = model.get_device()
    seq_len = model.config.seq_len
    context_len = model.config.context_len
    chars_per_row = 64

    # Set a fixed width to prevent Rich panel overflow and escape code issues
    console = Console(width=80)
    console.print(f"\n[bold cyan]Generating {num_blocks} blocks[/bold cyan]")
    console.print(f"Context length: {context_len}")
    console.print(f"Confidence threshold: {confidence_threshold}\n")

    prev_context = None

    with Live(console=console, refresh_per_second=20) as live:
        for block_idx in range(num_blocks):
            context_tokens = None
            if context_len > 0:
                if block_idx == 0 and dataset_tokens is not None:
                    context_tokens = dataset_tokens[:context_len].unsqueeze(0).to(device)
                elif block_idx > 0 and prev_context is not None:
                    context_tokens = prev_context.unsqueeze(0)

            x = torch.full((1, seq_len), model.config.mask_token_id, dtype=torch.long, device=device)

            if context_tokens is not None:
                x[:, :context_len] = context_tokens

            masked_positions = torch.ones(1, seq_len, dtype=torch.bool, device=device)
            if context_tokens is not None:
                masked_positions[:, :context_len] = False

            with torch.no_grad():
                step = 0
                while masked_positions.any():
                    # Use the shared sampling step from the model
                    x, masked_positions = model._confidence_sampling_step(
                        x, masked_positions, step, temperature, confidence_threshold
                    )

                    # Render current state
                    display_text = _render_state(
                        x[0].cpu(),
                        masked_positions[0].cpu(),
                        seq_len,
                        chars_per_row,
                    )

                    num_masked = masked_positions.sum().item()
                    title = f"Block {block_idx + 1}/{num_blocks} | Step {step} | Remaining: {num_masked} tokens"

                    panel = Panel(
                        display_text,
                        title=f"[bold green]{title}[/bold green]",
                        border_style="cyan",
                        padding=(1, 2),
                    )
                    live.update(panel)

                    step += 1

            if context_len > 0:
                prev_context = x[0, -context_len:]

    console.print("\n[bold green]✓ Generation complete![/bold green]\n")


def _render_state(
    frame_tokens: torch.Tensor,
    mask: torch.Tensor,
    seq_len: int,
    chars_per_row: int,
) -> Text:
    """Render the current generation state as Rich Text."""
    text = Text()

    for idx in range(seq_len):
        # Add newline for wrapping
        if idx > 0 and idx % chars_per_row == 0:
            text.append("\n")

        if mask[idx]:
            text.append("█", style="yellow")
        else:
            char = decode_tokens([frame_tokens[idx]])
            text.append(char, style="bold white")

    return text


def main() -> None:
    """Run the visualization workflow from the command line."""
    parser = argparse.ArgumentParser(description="Visualize diffusion text generation")
    parser.add_argument(
        "--blocks",
        type=int,
        default=6,
        help="Number of blocks to generate (default: 6)",
    )
    args = parser.parse_args()

    # Device
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}\n")

    # Load model
    checkpoint_path = "checkpoints/diffusion_transformer.pth"
    print(f"Loading model from {checkpoint_path}...")
    model = load_model(checkpoint_path, device)
    print("Model loaded!\n")

    # Load dataset tokens for initial context if context_len > 0
    dataset_tokens = None
    if model.config.context_len > 0:
        print("Loading initial context from dataset...")
        dataset_tokens = load_initial_context("data/tiny_shakespeare.txt", model.config.seq_len)
        print(f"Loaded {len(dataset_tokens)} tokens\n")

    # Generate with visualization
    generate_with_visualization(
        model, num_blocks=args.blocks, temperature=1.0, dataset_tokens=dataset_tokens, confidence_threshold=0.95
    )


if __name__ == "__main__":
    main()
