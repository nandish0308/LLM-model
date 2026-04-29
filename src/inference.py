"""
inference.py  --  Inference Engine  (with Repetition Penalty + No-Repeat-NGram)

Loads the trained model checkpoint + tokenizer, generates answers using
beam search with:
  - Repetition penalty  : discourages repeating the same token
  - No-repeat-ngram     : hard blocks any n-gram that already appeared
  - Length normalization: prevents short/long answer bias

Completely offline — no internet, no external models.
"""
import os
import math
import torch
from pathlib import Path
from typing import List, Set, Tuple

from .tokenizer import StateTokenizer
from .transformer import IndiaLLM, load_checkpoint


# ─────────────────────────────────────────────────────────────────────────────
# Repetition helpers
# ─────────────────────────────────────────────────────────────────────────────

def apply_repetition_penalty(
    logits    : torch.Tensor,   # (vocab_size,)
    generated : List[int],
    penalty   : float = 2.5,
) -> torch.Tensor:
    """
    For every token that already appeared in `generated`, divide its
    raw logit score by `penalty` (if positive) or multiply by `penalty`
    (if negative).  This makes the model less likely to repeat itself.

    penalty=1.0  → no effect
    penalty=2.0  → moderately discourages repetition
    penalty=3.0  → strongly discourages repetition
    """
    for token_id in set(generated):
        if logits[token_id] > 0:
            logits[token_id] /= penalty
        else:
            logits[token_id] *= penalty
    return logits


def get_banned_ngram_tokens(
    generated  : List[int],
    ngram_size : int = 3,
) -> Set[int]:
    """
    Hard-block any token that would create a repeated n-gram.

    Example with ngram_size=3:
      generated = [10, 20, 30, 10, 20]
      last 2-gram = (10, 20)  → this already appeared at pos 0
      → ban token 30 (because [10,20,30] already exists)
    """
    if ngram_size <= 0 or len(generated) < ngram_size:
        return set()

    prefix_len = ngram_size - 1
    prefix     = tuple(generated[-prefix_len:])
    banned     = set()

    for i in range(len(generated) - prefix_len):
        if tuple(generated[i : i + prefix_len]) == prefix:
            next_token = generated[i + prefix_len]
            banned.add(next_token)

    return banned


# ─────────────────────────────────────────────────────────────────────────────
# Inference Engine
# ─────────────────────────────────────────────────────────────────────────────

class InferenceEngine:
    """
    Wraps the trained IndiaLLM for answer generation.

    Generation strategy options:
      beam_width=1  → greedy (fastest)
      beam_width>1  → beam search with repetition penalty + no-repeat-ngram
    """

    def __init__(
        self,
        checkpoint_dir   : str   = "./models/checkpoints",
        tokenizer_dir    : str   = "./models/tokenizer",
        device           : str   = "auto",
        repetition_penalty: float = 2.5,
        no_repeat_ngram  : int   = 3,
    ):
        self.rep_penalty    = repetition_penalty
        self.no_repeat_ngram = no_repeat_ngram

        # ── Device ─────────────────────────────────────────────────────
        if device == "auto":
            if torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self._device = torch.device("mps")
            else:
                self._device = torch.device("cpu")
        else:
            self._device = torch.device(device)

        # ── Tokenizer ──────────────────────────────────────────────────
        self.tokenizer = StateTokenizer(model_dir=tokenizer_dir)
        self.tokenizer.load()

        # ── Load model config from .env ─────────────────────────────────
        def _env(key, default):
            env_path = Path(__file__).parent.parent / ".env"
            if env_path.exists():
                with open(env_path) as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("#") or "=" not in line:
                            continue
                        k, _, v = line.partition("=")
                        if k.strip() == key:
                            return v.split("#")[0].strip()
            return default

        # ── Find checkpoint ─────────────────────────────────────────────
        ckpt_path = Path(checkpoint_dir) / "best_model.pt"
        if not ckpt_path.exists():
            all_ckpts = sorted(Path(checkpoint_dir).glob("epoch_*.pt"))
            if not all_ckpts:
                raise FileNotFoundError(
                    f"No checkpoint found in {checkpoint_dir}.\n"
                    "Run  python train.py  first."
                )
            ckpt_path = all_ckpts[-1]

        raw = torch.load(str(ckpt_path), map_location="cpu")

        # ── Build model ─────────────────────────────────────────────────
        vocab_size = self.tokenizer.vocab_size()
        self.model = IndiaLLM(
            vocab_size     = vocab_size,
            d_model        = int(_env("EMBED_DIM",           "128")),
            num_heads      = int(_env("NUM_HEADS",           "4")),
            num_enc_layers = int(_env("NUM_ENCODER_LAYERS",  "3")),
            num_dec_layers = int(_env("NUM_DECODER_LAYERS",  "3")),
            d_ff           = int(_env("FF_DIM",              "512")),
            max_len        = int(_env("MAX_SEQ_LEN",         "128")),
            dropout        = 0.0,
        )
        self.model.load_state_dict(raw["model_state_dict"])
        self.model.to(self._device)
        self.model.eval()

        self.max_len = int(_env("MAX_SEQ_LEN",       "128"))
        self.max_out = int(_env("MAX_OUTPUT_TOKENS",  "100"))

    # ─────────────────────────────────────────────────────────────────────
    # Public interface
    # ─────────────────────────────────────────────────────────────────────

    def answer(self, question: str, beam_width: int = 4) -> str:
        """Generate an answer for the given question."""
        # Tokenize question → padded tensor
        src_ids = self.tokenizer.encode(question.lower())
        src_ids = src_ids[: self.max_len]
        src = torch.tensor(
            self.tokenizer.pad_sequence(src_ids, self.max_len),
            dtype=torch.long,
        ).unsqueeze(0).to(self._device)

        if beam_width <= 1:
            token_ids = self._greedy_decode(src)
        else:
            token_ids = self._beam_search(src, beam_width)

        result = self.tokenizer.decode(token_ids).strip()
        return result if result else "I don't know. Please rephrase your question."

    # ─────────────────────────────────────────────────────────────────────
    # Greedy decoding  (with repetition penalty + no-repeat-ngram)
    # ─────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _greedy_decode(self, src: torch.Tensor) -> List[int]:
        enc_out   = self.model.encode(src)
        eos_id    = self.tokenizer.eos_id()
        bos_id    = self.tokenizer.bos_id()
        pad_id    = self.tokenizer.pad_id()
        generated = [bos_id]

        for _ in range(self.max_out):
            tgt_seq = torch.tensor(
                self.tokenizer.pad_sequence(generated, self.max_len),
                dtype=torch.long,
            ).unsqueeze(0).to(self._device)

            logits = self.model.decode_step(tgt_seq, enc_out, src)
            step_logits = logits[0, len(generated) - 1, :].clone()

            # Apply repetition penalty
            step_logits = apply_repetition_penalty(
                step_logits, generated[1:], self.rep_penalty
            )
            # Block n-grams that already appeared
            banned = get_banned_ngram_tokens(generated[1:], self.no_repeat_ngram)
            for b in banned:
                step_logits[b] = float("-inf")

            next_id = int(step_logits.argmax())
            generated.append(next_id)
            if next_id == eos_id:
                break

        return [t for t in generated if t not in (bos_id, eos_id, pad_id)]

    # ─────────────────────────────────────────────────────────────────────
    # Beam search  (with repetition penalty + no-repeat-ngram)
    # ─────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _beam_search(self, src: torch.Tensor, beam_width: int) -> List[int]:
        """
        Beam search with:
          - Repetition penalty    : applied to each beam's full history
          - No-repeat-ngram       : hard ban repeated n-grams per beam
          - Length normalisation  : score = log_prob / length^alpha
        """
        enc_out    = self.model.encode(src)
        eos_id     = self.tokenizer.eos_id()
        bos_id     = self.tokenizer.bos_id()
        pad_id     = self.tokenizer.pad_id()
        alpha      = 0.7   # length normalisation exponent

        # Each beam: (log_prob, [token_ids])
        beams     = [(0.0, [bos_id])]
        completed = []

        for step in range(self.max_out):
            if not beams:
                break

            candidates = []

            for log_prob, seq in beams:
                tgt_seq = torch.tensor(
                    self.tokenizer.pad_sequence(seq, self.max_len),
                    dtype=torch.long,
                ).unsqueeze(0).to(self._device)

                logits = self.model.decode_step(tgt_seq, enc_out, src)
                pos    = min(len(seq) - 1, self.max_len - 1)

                # Raw logits at current position
                step_logits = logits[0, pos, :].clone()

                # 1. Repetition penalty (exclude BOS)
                step_logits = apply_repetition_penalty(
                    step_logits, seq[1:], self.rep_penalty
                )

                # 2. No-repeat-ngram — hard ban
                banned = get_banned_ngram_tokens(seq[1:], self.no_repeat_ngram)
                for b in banned:
                    step_logits[b] = float("-inf")

                # To log-probs
                log_probs = torch.log_softmax(step_logits, dim=-1)

                # Expand top beam_width next tokens
                top_lp, top_idx = log_probs.topk(
                    min(beam_width * 2, log_probs.size(-1))
                )

                for lp, idx in zip(top_lp.tolist(), top_idx.tolist()):
                    if lp == float("-inf"):
                        continue
                    new_seq   = seq + [idx]
                    new_lp    = log_prob + lp

                    if idx == eos_id:
                        # Length-normalised score
                        norm = new_lp / (len(new_seq) ** alpha)
                        completed.append((norm, new_seq))
                    else:
                        candidates.append((new_lp, new_seq))

            # Keep top beam_width by raw log-prob
            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = candidates[:beam_width]

        # If nothing completed naturally, take best active beam
        for lp, seq in beams:
            norm = lp / max(1, len(seq) ** alpha)
            completed.append((norm, seq))

        completed.sort(key=lambda x: x[0], reverse=True)
        best_seq = completed[0][1] if completed else [bos_id]

        return [t for t in best_seq if t not in (bos_id, eos_id, pad_id)]
