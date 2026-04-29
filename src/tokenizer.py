"""
tokenizer.py  --  Custom BPE Tokenizer

Trains a Byte-Pair Encoding (BPE) tokenizer using SentencePiece,
but *trained from scratch* on our own India-states text corpus.
No pretrained vocabulary is used.

Usage:
  from src.tokenizer import StateTokenizer
  tok = StateTokenizer()
  tok.train(corpus_sentences)  # list[str]
  ids = tok.encode("What is the capital of Gujarat?")
  text = tok.decode(ids)
"""
import os
import json
from pathlib import Path
from typing import List, Optional

import sentencepiece as spm

from .dataset_builder import BOS, EOS, SEP

# ─────────────────────────────────────────────────────────────────────────────
# Special token definitions
# ─────────────────────────────────────────────────────────────────────────────
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS, EOS, SEP]

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SEP_ID = 4


class StateTokenizer:
    """
    A BPE tokenizer trained from scratch on our India-states corpus.

    Internally uses SentencePiece (BPE mode). The vocabulary includes
    5 special tokens + `vocab_size - 5` BPE subword units.
    """

    def __init__(self, model_dir: str = "./models/tokenizer"):
        self.model_dir  = Path(model_dir)
        self.model_path = self.model_dir / "india_llm.model"
        self.vocab_path = self.model_dir / "vocab_meta.json"
        self._sp        = None    # SentencePieceProcessor (loaded after train/load)

    # ─────────────────────────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────────────────────────

    def train(self, corpus: List[str], vocab_size: int = 2000) -> None:
        """
        Train BPE tokenizer on a list of raw text strings.
        Saves model to `model_dir/india_llm.model`.

        SentencePiece rules:
          - [PAD] → controlled via pad_id + pad_piece  (NOT in user_defined_symbols)
          - [UNK] → controlled via unk_id + unk_piece  (NOT in user_defined_symbols)
          - [BOS], [EOS], [SEP] → our custom tokens, go in user_defined_symbols

        Args:
            corpus     : list of sentences (questions + answers)
            vocab_size : total vocabulary size including special tokens
        """
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Write corpus to a temp file (SentencePiece needs a file path)
        corpus_file = self.model_dir / "_corpus.txt"
        corpus_file.write_text("\n".join(corpus), encoding="utf-8")

        model_prefix = str(self.model_dir / "india_llm")

        # Only our CUSTOM tokens go in user_defined_symbols.
        # [PAD] and [UNK] are already handled by pad_id / unk_id params.
        custom_symbols = ",".join([BOS, EOS, SEP])

        print(f"  [Tokenizer] Training BPE model  vocab_size={vocab_size}")
        spm.SentencePieceTrainer.train(
            input                  = str(corpus_file),
            model_prefix           = model_prefix,
            model_type             = "bpe",
            vocab_size             = vocab_size,
            # PAD at ID 0, UNK at ID 1 — handled exclusively here
            pad_id                 = PAD_ID,
            unk_id                 = UNK_ID,
            bos_id                 = -1,       # disable built-in BOS
            eos_id                 = -1,       # disable built-in EOS
            pad_piece              = PAD_TOKEN,
            unk_piece              = UNK_TOKEN,
            # BOS / EOS / SEP get IDs 2, 3, 4 as user-defined symbols
            user_defined_symbols   = custom_symbols,
            character_coverage     = 1.0,      # 100% — small ASCII corpus
            input_sentence_size    = 0,        # use every sentence
            shuffle_input_sentence = True,
            hard_vocab_limit       = False,    # allow less than vocab_size if data is small
        )

        # Clean up temp file
        corpus_file.unlink(missing_ok=True)

        # Load model and discover the actual assigned IDs
        self._load()
        self._discover_special_ids()

        # Persist metadata
        meta = {
            "vocab_size"    : self.vocab_size(),
            "special_tokens": [PAD_TOKEN, UNK_TOKEN, BOS, EOS, SEP],
            "pad_id"        : self._pad_id,
            "unk_id"        : self._unk_id,
            "bos_id"        : self._bos_id,
            "eos_id"        : self._eos_id,
            "sep_id"        : self._sep_id,
        }
        self.vocab_path.write_text(json.dumps(meta, indent=2))
        print(f"  [Tokenizer] Saved  →  {self.model_path}")
        print(f"  [Tokenizer] Vocab size : {self.vocab_size()}")
        print(f"  [Tokenizer] Token IDs  → "
              f"PAD={self._pad_id} UNK={self._unk_id} "
              f"BOS={self._bos_id} EOS={self._eos_id} SEP={self._sep_id}")

    # ─────────────────────────────────────────────────────────────────────────
    # Load
    # ─────────────────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load a previously trained tokenizer from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Tokenizer model not found at {self.model_path}.\n"
                "Run  python train.py  first."
            )
        self._load()
        # Restore IDs from metadata if available, else discover from vocab
        if self.vocab_path.exists():
            meta = json.loads(self.vocab_path.read_text())
            self._pad_id = meta.get("pad_id", PAD_ID)
            self._unk_id = meta.get("unk_id", UNK_ID)
            self._bos_id = meta.get("bos_id", BOS_ID)
            self._eos_id = meta.get("eos_id", EOS_ID)
            self._sep_id = meta.get("sep_id", SEP_ID)
        else:
            self._discover_special_ids()

    def _load(self) -> None:
        """Load the SentencePiece model file into memory."""
        self._sp = spm.SentencePieceProcessor()
        self._sp.load(str(self.model_path))
        # Initialise ID attributes with safe defaults
        self._pad_id = PAD_ID
        self._unk_id = UNK_ID
        self._bos_id = BOS_ID
        self._eos_id = EOS_ID
        self._sep_id = SEP_ID

    def _discover_special_ids(self) -> None:
        """
        Look up the actual token IDs assigned by SentencePiece for each
        special token.  user_defined_symbols does NOT guarantee fixed IDs,
        so we must query the vocab after training.
        """
        self._pad_id = self._sp.piece_to_id(PAD_TOKEN)   # always 0 (pad_id param)
        self._unk_id = self._sp.piece_to_id(UNK_TOKEN)   # always 1 (unk_id param)
        self._bos_id = self._sp.piece_to_id(BOS)         # first user_defined slot → 2
        self._eos_id = self._sp.piece_to_id(EOS)         # second  → 3
        self._sep_id = self._sp.piece_to_id(SEP)         # third   → 4

    def is_trained(self) -> bool:
        return self.model_path.exists()

    # ─────────────────────────────────────────────────────────────────────────
    # Encoding / Decoding
    # ─────────────────────────────────────────────────────────────────────────

    def encode(self, text: str) -> List[int]:
        """Convert a text string to a list of token IDs."""
        self._ensure_loaded()
        return self._sp.encode(text, out_type=int)

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        """Encode a batch of strings."""
        return [self.encode(t) for t in texts]

    def decode(self, ids: List[int]) -> str:
        """Convert token IDs back to a string, stripping special tokens."""
        self._ensure_loaded()
        special = {self._pad_id, self._bos_id, self._eos_id, self._sep_id}
        filtered = [i for i in ids if i not in special]
        return self._sp.decode(filtered)

    def decode_without_strip(self, ids: List[int]) -> str:
        """Decode including special token markers (for debugging)."""
        self._ensure_loaded()
        pieces = self._sp.id_to_piece(ids)
        return " ".join(pieces)

    # ─────────────────────────────────────────────────────────────────────────
    # Vocabulary helpers
    # ─────────────────────────────────────────────────────────────────────────

    def vocab_size(self) -> int:
        self._ensure_loaded()
        return self._sp.get_piece_size()

    def token_to_id(self, token: str) -> int:
        self._ensure_loaded()
        return self._sp.piece_to_id(token)

    def id_to_token(self, idx: int) -> str:
        self._ensure_loaded()
        return self._sp.id_to_piece(idx)

    def pad_id(self) -> int: return self._pad_id
    def bos_id(self) -> int: return self._bos_id
    def eos_id(self) -> int: return self._eos_id
    def sep_id(self) -> int: return self._sep_id

    # ─────────────────────────────────────────────────────────────────────────
    # Padding helper
    # ─────────────────────────────────────────────────────────────────────────

    def pad_sequence(self, ids: List[int], max_len: int) -> List[int]:
        """Truncate or right-pad a sequence to max_len."""
        ids = ids[:max_len]
        ids += [PAD_ID] * (max_len - len(ids))
        return ids

    def _ensure_loaded(self):
        if self._sp is None:
            raise RuntimeError(
                "Tokenizer not loaded. Call .train() or .load() first."
            )


if __name__ == "__main__":
    # Smoke test
    tok = StateTokenizer(model_dir="./models/tokenizer")

    sample_corpus = [
        "The capital of Gujarat is Gandhinagar.",
        "What is the population of Maharashtra?",
        "The area of Rajasthan is 342,239 square kilometers.",
        "Uttar Pradesh is the most populated state.",
        "[SEP] [BOS] [EOS] [PAD]",  # teach the tokenizer special tokens
    ]

    tok.train(sample_corpus, vocab_size=200)

    text = "Capital of Gujarat?"
    ids  = tok.encode(text)
    back = tok.decode(ids)
    print(f"Original : {text}")
    print(f"Encoded  : {ids}")
    print(f"Decoded  : {back}")
    print(f"Vocab sz : {tok.vocab_size()}")
