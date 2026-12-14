"""Fast TinyStories dataset downloader, BPE tokenizer (vocab=4096), and binary token loader."""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
import torch


DATASET_URLS = [
    (
        "tinystories_v2_valid",
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    ),
    (
        "tinystories_v1_valid",
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
    ),
    (
        "tinyshakespeare",
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    ),
]


def download_corpus(cache_dir: str, max_bytes: int = 16 * 1024 * 1024) -> Tuple[Path, str]:
    """Download real English text corpus (TinyStories ~16 MB slice for fast tokenization)."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    txt_path = cache / "corpus.txt"
    meta_path = cache / "corpus_source.txt"

    if txt_path.exists() and txt_path.stat().st_size > 100_000:
        src = meta_path.read_text().strip() if meta_path.exists() else "cached"
        return txt_path, src

    last_err = None
    for name, url in DATASET_URLS:
        try:
            t0 = time.time()
            print(f"[data] Downloading {name} from {url} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "TernaWave-Research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read(max_bytes)
            if len(data) < 100_000:
                raise RuntimeError(f"Downloaded file too small: {len(data)} bytes")
            # Cut cleanly at last newline to keep UTF-8 valid
            last_nl = data.rfind(b"\n")
            if last_nl > 0:
                data = data[: last_nl + 1]
            txt_path.write_bytes(data)
            meta_path.write_text(name)
            print(
                f"[data] Downloaded {name}: {len(data) / (1024*1024):.2f} MB in {time.time()-t0:.2f}s",
                flush=True,
            )
            return txt_path, name
        except Exception as e:
            print(f"[data] Warning: failed {name}: {e}", flush=True)
            last_err = e

    raise RuntimeError(f"Failed to download any corpus: {last_err}")


def build_or_load_tokenizer(corpus_path: Path, cache_dir: str, vocab_size: int = 4096):
    """Train or load a deterministic Rust ByteLevel BPE tokenizer (vocab_size=4096)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok_path = Path(cache_dir) / f"tokenizer_bpe_{vocab_size}.json"
    if tok_path.exists():
        return Tokenizer.from_file(str(tok_path)), tok_path

    t0 = time.time()
    print(f"[data] Training ByteLevel BPE tokenizer (vocab={vocab_size})...", flush=True)
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train([str(corpus_path)], trainer)
    tokenizer.save(str(tok_path))
    print(f"[data] Trained BPE tokenizer in {time.time()-t0:.2f}s -> {tok_path}", flush=True)
    return tokenizer, tok_path


def prepare_dataset(
    cache_dir: str = "data_cache",
    vocab_size: int = 4096,
    val_fraction: float = 0.05,
    max_bytes: int = 16 * 1024 * 1024,
):
    """Download, tokenize, and cache train/val uint16 token arrays."""
    corpus_path, src_name = download_corpus(cache_dir, max_bytes=max_bytes)
    tokenizer, tok_path = build_or_load_tokenizer(corpus_path, cache_dir, vocab_size=vocab_size)

    train_bin = Path(cache_dir) / f"train_v{vocab_size}.bin"
    val_bin = Path(cache_dir) / f"val_v{vocab_size}.bin"

    if not (train_bin.exists() and val_bin.exists()):
        t0 = time.time()
        text = corpus_path.read_text(encoding="utf-8", errors="ignore")
        # Encode in chunks so Rust tokenizers stays fast and low-RAM
        chunk_size = 512 * 1024
        ids_list = []
        for i in range(0, len(text), chunk_size):
            enc = tokenizer.encode(text[i : i + chunk_size])
            ids_list.append(np.array(enc.ids, dtype=np.uint16))
        all_ids = np.concatenate(ids_list)
        n_val = max(4096, int(len(all_ids) * val_fraction))
        train_ids = all_ids[:-n_val]
        val_ids = all_ids[-n_val:]
        train_ids.tofile(str(train_bin))
        val_ids.tofile(str(val_bin))
        print(
            f"[data] Tokenized {len(all_ids):,} tokens (train={len(train_ids):,}, val={len(val_ids):,}) "
            f"in {time.time()-t0:.2f}s",
            flush=True,
        )

    train_data = np.fromfile(str(train_bin), dtype=np.uint16)
    val_data = np.fromfile(str(val_bin), dtype=np.uint16)
    return train_data, val_data, tokenizer, tok_path, src_name


def sample_batch(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([data[s : s + seq_len] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
