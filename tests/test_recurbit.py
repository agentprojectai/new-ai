import unittest

import torch

from model.recurbit import (CONFIGS, DiagonalSSMMixer, RecurBitConfig, RecurBitLM,
                            TernaryLinear, bytes_to_tokens, tokens_to_bytes)


class RecurBitTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_config_shapes_and_forward(self):
        cfg = CONFIGS["small"]
        model = RecurBitLM(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 17))
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, 17, cfg.vocab_size))
        self.assertTrue(torch.isfinite(y).all())

    def test_causal_chunked_forward_matches_step(self):
        torch.manual_seed(4)
        cfg = RecurBitConfig(d_model=16, n_layers=1, n_heads=2, head_dim=8,
                             state_size=3, mlp_hidden=24, chunk_size=4,
                             use_ternary=False)
        mixer = DiagonalSSMMixer(cfg).eval()
        x = torch.randn(2, 11, 16)
        parallel = mixer(x)
        state = mixer.init_state(2)
        recurrent = []
        with torch.no_grad():
            for i in range(x.size(1)):
                y, state = mixer.step(x[:, i], state)
                recurrent.append(y)
        recurrent = torch.stack(recurrent, dim=1)
        torch.testing.assert_close(parallel, recurrent, rtol=2e-5, atol=2e-5)

    def test_full_model_step_matches_parallel(self):
        torch.manual_seed(5)
        cfg = RecurBitConfig(d_model=16, n_layers=2, n_heads=2, head_dim=8,
                             state_size=3, mlp_hidden=24, chunk_size=4,
                             use_ternary=False)
        model = RecurBitLM(cfg).eval()
        tokens = torch.randint(0, cfg.vocab_size, (1, 8))
        parallel = model(tokens)
        states = model.init_states(1)
        outs = []
        with torch.no_grad():
            for i in range(tokens.size(1)):
                y, states = model.step(tokens[:, i], states)
                outs.append(y)
        recurrent = torch.stack(outs, dim=1)
        torch.testing.assert_close(parallel, recurrent, rtol=3e-5, atol=3e-5)

    def test_ternary_values_and_gradients(self):
        layer = TernaryLinear(12, 7, use_ternary=True)
        x = torch.randn(2, 12, requires_grad=True)
        layer(x).square().mean().backward()
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        vals = layer.ternary_values().unique().tolist()
        self.assertTrue(set(vals).issubset({-1.0, 0.0, 1.0}))

    def test_byte_roundtrip(self):
        raw = b"Hello, \\xe2\\x98\\x83"
        self.assertEqual(tokens_to_bytes(bytes_to_tokens(raw)), raw)

    def test_generation_and_fixed_state(self):
        cfg = CONFIGS["small"]
        model = RecurBitLM(cfg).eval()
        result = model.generate([3, 4, 5], max_new=4, top_k=5)
        self.assertEqual(len(result), 7)
        self.assertEqual(model.state_bytes(), cfg.n_layers * cfg.n_heads * cfg.head_dim * cfg.state_size * 4)


if __name__ == "__main__":
    unittest.main()
