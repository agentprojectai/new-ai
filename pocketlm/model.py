"""Compact budgeted suffix-backoff model, implemented with the Python stdlib."""

from __future__ import annotations

import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

TOKEN_RE = re.compile(r"[^\W_]+|_+|[^\w\s]", re.UNICODE)
PUNCT_NO_SPACE_BEFORE = set(".,!?;:%)]}»”’…")
PUNCT_NO_SPACE_AFTER = set("([{«“‘")


def tokenize(text: str) -> list[str]:
    """Lowercase and split into words/punctuation without external tokenizers."""
    return TOKEN_RE.findall(text.lower())


def detokenize(tokens: Iterable[str]) -> str:
    out = ""
    for token in tokens:
        if not out:
            out = token
        elif token in PUNCT_NO_SPACE_BEFORE or out[-1] in PUNCT_NO_SPACE_AFTER:
            out += token
        else:
            out += " " + token
    return out


class PocketLM:
    """A memory-bounded variable-order next-token model.

    For each retained context, counts are stored only for its most frequent
    outgoing edges. At inference, distributions are recursively mixed from
    order zero upward. The interpolation weight is support/(support + alpha),
    so sparse longer suffixes naturally defer to their backoff distribution.
    """

    FORMAT_VERSION = 1
    MAX_EDGES_PER_CONTEXT = 32

    def __init__(self, vocab: list[str], counts: dict[int, dict[tuple[int, ...], Counter[int]]],
                 max_order: int, alpha: float = 4.0):
        if not vocab or len(set(vocab)) != len(vocab):
            raise ValueError("vocabulary must be non-empty and unique")
        if max_order < 1:
            raise ValueError("max_order must be at least 1")
        if alpha <= 0:
            raise ValueError("alpha must be greater than zero")
        self.vocab = vocab
        self.word_to_id = {word: i for i, word in enumerate(vocab)}
        self.counts = counts
        self.max_order = max_order
        self.alpha = float(alpha)
        self.unk_id = self.word_to_id.get("<unk>", 0)

    @classmethod
    def train(cls, texts: Iterable[str], max_order: int = 5,
              context_budget: int = 12000, alpha: float = 4.0) -> "PocketLM":
        if max_order < 1 or max_order > 12:
            raise ValueError("max_order must be between 1 and 12")
        if context_budget < max_order + 1:
            raise ValueError("context_budget must be at least max_order + 1")

        sequences = [tokenize(text) + ["</s>"] for text in texts if text.strip()]
        if not sequences:
            raise ValueError("training text is empty")
        vocab = ["<unk>"] + sorted({token for seq in sequences for token in seq if token != "<unk>"})
        word_to_id = {word: i for i, word in enumerate(vocab)}
        raw: dict[int, dict[tuple[int, ...], Counter[int]]] = {
            order: defaultdict(Counter) for order in range(max_order + 1)
        }
        for seq in sequences:
            ids = [word_to_id[token] for token in seq]
            for pos, target in enumerate(ids):
                for order in range(min(max_order, pos) + 1):
                    context = tuple(ids[pos - order:pos]) if order else ()
                    raw[order][context][target] += 1

        # Reserve room for every suffix order first; spend the remaining budget
        # on frequent contexts, shortest order first so useful backoffs survive.
        counts: dict[int, dict[tuple[int, ...], Counter[int]]] = {}
        remaining = context_budget
        for order in range(max_order + 1):
            layer = raw[order]
            if order == 0:
                ranked = sorted(layer.items(), key=lambda item: (-sum(item[1].values()), item[0]))
                keep = min(len(ranked), max(1, remaining - max_order))
                ranked = ranked[:keep]
            else:
                keep = min(len(layer), max(1, remaining - (max_order - order)))
                ranked = sorted(layer.items(), key=lambda item: (-sum(item[1].values()), item[0]))[:keep]
            kept: dict[tuple[int, ...], Counter[int]] = {}
            for context, edges in ranked:
                best = edges.most_common(cls.MAX_EDGES_PER_CONTEXT)
                kept[context] = Counter(dict(best))
            counts[order] = kept
            remaining = max(0, remaining - len(kept))
            if remaining == 0 and order < max_order:
                # A valid budget always leaves at least one slot per remaining order.
                raise ValueError("context_budget too small to retain a backoff at every order")
        return cls(vocab, counts, max_order, alpha)

    def _distribution(self, context: tuple[int, ...]) -> dict[int, float]:
        distribution: dict[int, float] = {}
        for order in range(self.max_order + 1):
            suffix = context[-order:] if order else ()
            edges = self.counts.get(order, {}).get(suffix)
            if not edges:
                continue
            total = sum(edges.values())
            if total <= 0:
                continue
            local = {token: count / total for token, count in edges.items()}
            weight = total / (total + self.alpha)
            mixed: dict[int, float] = {token: (1.0 - weight) * prob
                                       for token, prob in distribution.items()}
            for token, prob in local.items():
                mixed[token] = mixed.get(token, 0.0) + weight * prob
            distribution = mixed
        if not distribution:
            # Models always contain an unigram; this protects damaged/old files.
            return {self.unk_id: 1.0}
        norm = sum(distribution.values())
        # Canonical iteration order keeps seeded sampling identical after serialization.
        return {token: distribution[token] / norm for token in sorted(distribution)}

    def probabilities(self, context_tokens: Iterable[str]) -> dict[str, float]:
        """Return next-token probabilities, primarily useful for evaluation."""
        ids = [self.word_to_id.get(token.lower(), self.unk_id) for token in context_tokens]
        dist = self._distribution(tuple(ids[-self.max_order:]))
        return {self.vocab[token]: probability for token, probability in dist.items()}

    def sample(self, prompt: str = "", tokens: int = 40, seed: int = 0,
               temperature: float = 0.85) -> str:
        if tokens < 0:
            raise ValueError("tokens must not be negative")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        generated = tokenize(prompt)
        ids = [self.word_to_id.get(token, self.unk_id) for token in generated]
        rng = random.Random(seed)
        for _ in range(tokens):
            distribution = self._distribution(tuple(ids[-self.max_order:]))
            candidates = [(token, math.pow(prob, 1.0 / temperature))
                          for token, prob in distribution.items() if prob > 0]
            total = sum(weight for _, weight in candidates)
            threshold = rng.random() * total
            chosen = candidates[-1][0]
            for token, weight in candidates:
                threshold -= weight
                if threshold <= 0:
                    chosen = token
                    break
            if self.vocab[chosen] == "</s>":
                break
            ids.append(chosen)
            generated.append(self.vocab[chosen])
        return detokenize(generated)

    def evaluate(self, text: str) -> dict[str, float | int]:
        tokens = tokenize(text)
        ids = [self.word_to_id.get(token, self.unk_id) for token in tokens]
        known_positions = [pos for pos, token in enumerate(tokens) if token in self.word_to_id]
        loss = 0.0
        for pos in known_positions:
            context = tuple(ids[max(0, pos - self.max_order):pos])
            probability = self._distribution(context).get(ids[pos], 1e-12)
            loss -= math.log(max(probability, 1e-12))
        scored = len(known_positions)
        mean = loss / scored if scored else 0.0
        return {"tokens": len(tokens), "scored_tokens": scored,
                "oov_tokens": len(tokens) - scored,
                "cross_entropy_nats": mean, "perplexity": math.exp(mean) if scored else 0.0}

    @property
    def context_count(self) -> int:
        return sum(len(layer) for layer in self.counts.values())

    @property
    def edge_count(self) -> int:
        return sum(len(edges) for layer in self.counts.values() for edges in layer.values())

    def save(self, path: str | Path) -> None:
        payload = {
            "format_version": self.FORMAT_VERSION,
            "max_order": self.max_order,
            "alpha": self.alpha,
            "vocab": self.vocab,
            "counts": {
                str(order): {
                    ",".join(map(str, context)): sorted(edges.items())
                    for context, edges in sorted(layer.items())
                }
                for order, layer in self.counts.items()
            },
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
                stream.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))

    @classmethod
    def load(cls, path: str | Path) -> "PocketLM":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported model format version")
        vocab = payload["vocab"]
        counts: dict[int, dict[tuple[int, ...], Counter[int]]] = {}
        for order_text, layer in payload["counts"].items():
            order = int(order_text)
            counts[order] = {}
            for key, edges in layer.items():
                context = tuple(int(value) for value in key.split(",")) if key else ()
                if len(context) != order:
                    raise ValueError("invalid context length in model")
                edge_counts = Counter({int(token): int(count) for token, count in edges})
                if any(token < 0 or token >= len(vocab) or count <= 0
                       for token, count in edge_counts.items()):
                    raise ValueError("invalid edge in model")
                counts[order][context] = edge_counts
        return cls(vocab, counts, int(payload["max_order"]), float(payload["alpha"]))
