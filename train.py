"""
train.py  --  End-to-End Training Script

Steps:
  1. Connect to MySQL and load all state rows
  2. Generate Q&A pairs with dataset_builder
  3. Train our custom BPE tokenizer on the corpus
  4. Build PyTorch Dataset + DataLoader
  5. Train our custom Transformer with:
       - Teacher-forcing cross-entropy loss
       - AdamW optimizer
       - Linear warmup + cosine LR schedule
       - Gradient clipping
       - Checkpoint saving every N epochs

Usage:
  python train.py              # full training run
  python train.py --epochs 30  # override epoch count
  python train.py --resume     # continue from latest checkpoint
"""
import os
import sys
import math
import time
import argparse
from pathlib import Path

# Allow src imports
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from src.db_setup import get_connection, fetch_all_states
from src.dataset_builder import build_dataset, format_for_training, get_text_corpus
from src.tokenizer import StateTokenizer
from src.transformer import IndiaLLM, save_checkpoint, load_checkpoint

console = Console()

def _read_env_file() -> dict:
    """Read .env file directly, ignoring shell environment variables."""
    from pathlib import Path
    values = {}
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, _, v = line.partition("=")
                    values[k.strip()] = v.split("#")[0].strip()
    return values


def get_config() -> dict:
    env = _read_env_file()
    return {
        "vocab_size"        : int(env.get("VOCAB_SIZE",           "8000")),
        "embed_dim"         : int(env.get("EMBED_DIM",            "512")),
        "num_heads"         : int(env.get("NUM_HEADS",            "8")),
        "num_encoder_layers": int(env.get("NUM_ENCODER_LAYERS",   "4")),
        "num_decoder_layers": int(env.get("NUM_DECODER_LAYERS",   "4")),
        "ff_dim"            : int(env.get("FF_DIM",               "2048")),
        "dropout"           : float(env.get("DROPOUT",            "0.1")),
        "max_seq_len"       : int(env.get("MAX_SEQ_LEN",          "128")),
        "epochs"            : int(env.get("EPOCHS",               "60")),
        "batch_size"        : int(env.get("BATCH_SIZE",           "32")),
        "lr"                : float(env.get("LEARNING_RATE",      "0.0003")),
        "warmup_steps"      : int(env.get("WARMUP_STEPS",         "200")),
        "grad_clip"         : float(env.get("GRAD_CLIP",          "1.0")),
        "checkpoint_dir"    : env.get("CHECKPOINT_DIR",           "./models/checkpoints"),
        "checkpoint_every"  : int(env.get("CHECKPOINT_EVERY",     "10")),
        "tokenizer_dir"     : "./models/tokenizer",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class QADataset(Dataset):
    """
    Wraps Q&A pairs into encoder-decoder sequences.
    Applies dynamic padding inside collate_fn.
    """

    def __init__(self, qa_pairs, tokenizer: StateTokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.samples   = []

        bos = tokenizer.bos_id()
        eos = tokenizer.eos_id()

        for qa in qa_pairs:
            q_ids = tokenizer.encode(qa["q"])
            a_ids = tokenizer.encode(qa["a"])

            # Truncate
            q_ids = q_ids[: max_len - 1]
            a_ids = a_ids[: max_len - 2]

            src = q_ids
            tgt = [bos] + a_ids
            out = a_ids + [eos]

            self.samples.append((
                torch.tensor(src, dtype=torch.long),
                torch.tensor(tgt, dtype=torch.long),
                torch.tensor(out, dtype=torch.long),
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def get_collate_fn(pad_id: int):
    def collate_fn(batch):
        srcs, tgts, outs = zip(*batch)
        
        # pad_sequence expects a list of tensors and pads them
        from torch.nn.utils.rnn import pad_sequence
        srcs = pad_sequence(srcs, batch_first=True, padding_value=pad_id)
        tgts = pad_sequence(tgts, batch_first=True, padding_value=pad_id)
        outs = pad_sequence(outs, batch_first=True, padding_value=pad_id)
        
        return srcs, tgts, outs
    return collate_fn


# ─────────────────────────────────────────────────────────────────────────────
# Learning rate schedule: Linear warmup + cosine decay
# ─────────────────────────────────────────────────────────────────────────────

def get_lr_scheduler(optimizer, warmup_steps: int, total_steps: int) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(
    model      : IndiaLLM,
    loader     : DataLoader,
    optimizer  : AdamW,
    scheduler  : LambdaLR,
    criterion  : nn.CrossEntropyLoss,
    device     : torch.device,
    grad_clip  : float,
) -> float:
    model.train()
    total_loss  = 0.0
    total_tokens = 0

    for src, tgt, out in loader:
        src = src.to(device)
        tgt = tgt.to(device)
        out = out.to(device)

        # Forward pass
        logits = model(src, tgt)   # (B, T, V)

        # Reshape for cross-entropy: (B*T, V) vs (B*T,)
        B, T, V = logits.shape
        loss = criterion(logits.view(B * T, V), out.view(B * T))

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        # Accumulate (count non-pad tokens for true avg)
        non_pad = (out != 0).sum().item()
        total_loss   += loss.item() * non_pad
        total_tokens += non_pad

    return total_loss / max(1, total_tokens)


def eval_epoch(
    model     : IndiaLLM,
    loader    : DataLoader,
    criterion : nn.CrossEntropyLoss,
    device    : torch.device,
) -> float:
    model.eval()
    total_loss   = 0.0
    total_tokens = 0
    with torch.no_grad():
        for src, tgt, out in loader:
            src = src.to(device)
            tgt = tgt.to(device)
            out = out.to(device)
            logits = model(src, tgt)
            B, T, V = logits.shape
            loss = criterion(logits.view(B * T, V), out.view(B * T))
            non_pad = (out != 0).sum().item()
            total_loss   += loss.item() * non_pad
            total_tokens += non_pad
    return total_loss / max(1, total_tokens)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    cfg = get_config()
    if args.epochs:
        cfg["epochs"] = args.epochs

    # ── Banner ────────────────────────────────────────────────────────────
    console.print(Panel.fit(
        "[bold cyan]  India States LLM  —  Training from Scratch[/bold cyan]\n"
        "[dim]Custom BPE Tokenizer  +  Custom Transformer (Encoder-Decoder)[/dim]",
        border_style="cyan",
    ))
    print_config(cfg)

    # ── Device setup ──────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")   # Apple Silicon GPU
    else:
        device = torch.device("cpu")
    console.print(f"[green]  Device: {device}[/green]")

    # ── Step 1: Load database ─────────────────────────────────────────────
    console.print("\n[yellow]Step 1/5[/yellow] Connecting to MySQL…")
    try:
        conn = get_connection()
        rows = fetch_all_states(conn)
        conn.close()
    except Exception as e:
        console.print(f"[red]Database error: {e}[/red]")
        sys.exit(1)
    console.print(f"[green]  Loaded {len(rows)} state records[/green]")

    # ── Step 2: Build Q&A dataset ─────────────────────────────────────────
    console.print("\n[yellow]Step 2/5[/yellow] Generating Q&A training pairs…")
    qa_pairs  = build_dataset(rows)
    corpus    = get_text_corpus(rows)
    console.print(f"[green]  Generated {len(qa_pairs)} Q&A pairs  |  Corpus size: {len(corpus)} sentences[/green]")

    # ── Step 3: Train tokenizer ───────────────────────────────────────────
    console.print("\n[yellow]Step 3/5[/yellow] Training custom BPE tokenizer…")
    tokenizer = StateTokenizer(model_dir=cfg["tokenizer_dir"])

    if tokenizer.is_trained() and not args.retrain_tokenizer:
        tokenizer.load()
        console.print(f"[green]  Loaded existing tokenizer  vocab={tokenizer.vocab_size()}[/green]")
    else:
        tokenizer.train(corpus, vocab_size=cfg["vocab_size"])

    # ── Step 4: Build DataLoaders ─────────────────────────────────────────
    console.print("\n[yellow]Step 4/5[/yellow] Building PyTorch Dataset…")
    full_dataset = QADataset(qa_pairs, tokenizer, cfg["max_seq_len"])

    # 90/10 train/val split
    val_size   = max(1, int(0.1 * len(full_dataset)))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    collate_fn = get_collate_fn(tokenizer.pad_id())

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"],
        shuffle=True, drop_last=False, num_workers=0,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"],
        shuffle=False, num_workers=0,
        collate_fn=collate_fn
    )
    console.print(
        f"[green]  Train samples: {train_size}  |  Val samples: {val_size}[/green]"
    )

    # ── Step 5: Build model ───────────────────────────────────────────────
    console.print("\n[yellow]Step 5/5[/yellow] Building custom Transformer…")
    model = IndiaLLM.from_config(cfg, vocab_size=tokenizer.vocab_size())
    model = model.to(device)

    # Resume from checkpoint?
    start_epoch = 0
    ckpt_dir    = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        checkpoints = sorted(ckpt_dir.glob("epoch_*.pt"))
        if checkpoints:
            latest = checkpoints[-1]
            console.print(f"[yellow]  Resuming from: {latest}[/yellow]")
            optimizer_tmp = AdamW(model.parameters(), lr=cfg["lr"])
            start_epoch, _ = load_checkpoint(model, optimizer_tmp, str(latest), str(device))
            start_epoch += 1
            console.print(f"[green]  Resuming from epoch {start_epoch}[/green]")

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=0.01,
        betas=(0.9, 0.98),
        eps=1e-9,
    )

    total_steps = cfg["epochs"] * len(train_loader)
    scheduler   = get_lr_scheduler(optimizer, cfg["warmup_steps"], total_steps)

    # Loss (ignore PAD tokens and use label smoothing)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id(), label_smoothing=0.1)

    # ── Training loop ─────────────────────────────────────────────────────
    console.print(f"\n[bold green]Starting training for {cfg['epochs']} epochs…[/bold green]\n")

    best_val_loss = float("inf")
    history       = []

    for epoch in range(start_epoch, cfg["epochs"]):
        t0 = time.time()

        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, cfg["grad_clip"]
        )
        val_loss = eval_epoch(model, val_loader, criterion, device)
        elapsed  = time.time() - t0
        lr_now   = scheduler.get_last_lr()[0]

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_ppl": math.exp(train_loss),
            "val_ppl": math.exp(val_loss),
        })

        # Console output
        console.print(
            f"  Epoch [{epoch+1:3d}/{cfg['epochs']}]  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"train_ppl={math.exp(train_loss):.1f}  val_ppl={math.exp(val_loss):.1f}  "
            f"lr={lr_now:.2e}  t={elapsed:.1f}s"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path     = ckpt_dir / "best_model.pt"
            save_checkpoint(model, optimizer, epoch, val_loss, str(best_path))
            console.print(f"    [bold green]New best model saved![/bold green]  val_loss={val_loss:.4f}")

        # Periodic checkpoint
        if (epoch + 1) % cfg["checkpoint_every"] == 0:
            path = ckpt_dir / f"epoch_{epoch+1:04d}.pt"
            save_checkpoint(model, optimizer, epoch, val_loss, str(path))

    # ── Final summary ─────────────────────────────────────────────────────
    console.print(Panel.fit(
        f"[bold green]Training Complete![/bold green]\n\n"
        f"  Best val loss : [cyan]{best_val_loss:.4f}[/cyan]  "
        f"(perplexity: {math.exp(best_val_loss):.2f})\n"
        f"  Best model    : [dim]{ckpt_dir}/best_model.pt[/dim]\n\n"
        f"  Start the CLI:\n"
        f"  [bold yellow]python cli.py[/bold yellow]",
        border_style="green",
    ))


def print_config(cfg: dict):
    t = Table(title="Training Config", box=box.SIMPLE, show_header=False)
    t.add_column("Key",   style="cyan")
    t.add_column("Value", style="white")
    for k, v in cfg.items():
        t.add_row(k, str(v))
    console.print(t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train India States LLM from scratch")
    parser.add_argument("--epochs",            type=int,  default=None,  help="Override epoch count")
    parser.add_argument("--resume",            action="store_true",       help="Resume from latest checkpoint")
    parser.add_argument("--retrain-tokenizer", action="store_true",       help="Force retrain the tokenizer")
    main(parser.parse_args())
