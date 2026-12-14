from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pocketlm.model import PocketLM, tokenize

CORPUS = "the green bird sings. the green bird flies. the small bird sings."


class PocketLMTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = PocketLM.train([CORPUS], max_order=3, context_budget=64)

    def test_tokenizer_keeps_punctuation_and_unicode(self) -> None:
        self.assertEqual(tokenize("Hello, world! Café."), ["hello", ",", "world", "!", "café", "."])

    def test_trains_within_context_budget(self) -> None:
        model = PocketLM.train([CORPUS], max_order=3, context_budget=8)
        self.assertLessEqual(model.context_count, 8)
        self.assertGreater(model.edge_count, 0)

    def test_distribution_is_normalized_and_unknown_context_falls_back(self) -> None:
        probs = self.model.probabilities(["never-seen", "before"])
        self.assertTrue(probs)
        self.assertAlmostEqual(sum(probs.values()), 1.0)
        self.assertTrue(all(prob >= 0 for prob in probs.values()))

    def test_sampling_is_repeatable_and_bounded(self) -> None:
        first = self.model.sample("the green", tokens=10, seed=42)
        second = self.model.sample("the green", tokens=10, seed=42)
        self.assertEqual(first, second)
        self.assertLessEqual(len(tokenize(first)), 12)

    def test_save_load_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json.gz"
            self.model.save(path)
            loaded = PocketLM.load(path)
            self.assertEqual(loaded.vocab, self.model.vocab)
            self.assertEqual(loaded.sample("the green", seed=9), self.model.sample("the green", seed=9))
            result = loaded.evaluate(CORPUS)
            self.assertEqual(result["tokens"], len(tokenize(CORPUS)))
            self.assertEqual(result["scored_tokens"], len(tokenize(CORPUS)))

    def test_evaluation_is_finite(self) -> None:
        result = self.model.evaluate(CORPUS)
        self.assertEqual(result["tokens"], len(tokenize(CORPUS)))
        self.assertGreater(result["perplexity"], 0)
        self.assertLess(result["perplexity"], float("inf"))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PocketLM.train(["  "], max_order=2)
        with self.assertRaises(ValueError):
            PocketLM.train([CORPUS], max_order=3, context_budget=3)
        with self.assertRaises(ValueError):
            self.model.sample(tokens=-1)
        with self.assertRaises(ValueError):
            self.model.sample(temperature=0)


if __name__ == "__main__":
    unittest.main()
