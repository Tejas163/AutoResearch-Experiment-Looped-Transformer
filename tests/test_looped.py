"""CPU unit tests for the looped transformer in train.py.

Run from the repository root:
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest
from pathlib import Path

# Keep optimizer steps eager even if the test host happens to have a GPU.
os.environ.setdefault("AUTORESEARCH_NO_COMPILE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from train import GPT, GPTConfig, build_model_config, causal_attention


def tiny_config(**overrides):
    defaults = dict(
        sequence_len=32,
        vocab_size=64,
        n_layer=2,
        n_loops=2,
        n_head=4,
        n_kv_head=2,  # exercise GQA on the CPU fallback attention path too
        n_embd=64,
        window_pattern="SL",
    )
    defaults.update(overrides)
    return GPTConfig(**defaults)


def make_model(seed=0, **overrides):
    torch.manual_seed(seed)
    model = GPT(tiny_config(**overrides))
    model.init_weights()
    with torch.no_grad():
        # Production init zeroes the output projections. Randomize them here so
        # attention/MLP paths are active in causality and gradient tests.
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=0.02)
            block.mlp.c_proj.weight.normal_(std=0.02)
    return model


class LoopedConfigTests(unittest.TestCase):
    def test_default_config_is_looped_with_baseline_width(self):
        cfg = build_model_config(depth=8, n_loops=2, vocab_size=8192, sequence_len=2048)
        self.assertEqual((cfg.n_layer, cfg.n_loops), (4, 2))
        self.assertEqual(cfg.n_effective_layers, 8)
        self.assertEqual((cfg.n_embd, cfg.n_head, cfg.n_kv_head), (512, 4, 4))

    def test_default_parameter_count_and_loop_equivalence(self):
        with torch.device("meta"):
            looped = GPT(build_model_config(depth=8, n_loops=2, vocab_size=8192, sequence_len=2048))
            unlooped = GPT(GPTConfig(
                sequence_len=2048, vocab_size=8192, n_layer=8, n_loops=1,
                n_head=4, n_kv_head=4, n_embd=512, window_pattern="SSSL",
            ))
        counts = looped.num_scaling_params()
        self.assertEqual(counts["total"], 29_361_424)
        self.assertEqual(sum(v for k, v in counts.items() if k != "total"), counts["total"])
        # Same width and effective depth as the 8-layer baseline -> same FLOPs/token,
        # but far fewer stored parameters because the four blocks are shared.
        self.assertLess(counts["total"], unlooped.num_scaling_params()["total"])
        self.assertEqual(looped.estimate_flops(), unlooped.estimate_flops())
        self.assertEqual(looped.window_sizes, unlooped.window_sizes)

    def test_build_model_config_rejects_bad_loop_counts(self):
        for depth, loops in [(8, 0), (8, -1), (8, 3), (3, 4)]:
            with self.subTest(depth=depth, loops=loops):
                with self.assertRaises(ValueError):
                    build_model_config(depth=depth, n_loops=loops)


class LoopedForwardTests(unittest.TestCase):
    def test_forward_shape_softcap_and_per_step_parameters(self):
        model = make_model()
        model.eval()
        x = torch.randint(0, 64, (2, 20))
        with torch.no_grad():
            logits = model(x)

        self.assertEqual(logits.shape, (2, 20, 64))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertLessEqual(logits.abs().max().item(), 15.0 + 1e-4)
        # Scalars and window schedule are sized by effective depth (2 * 2 = 4).
        self.assertEqual(model.resid_lambdas.shape, (4,))
        self.assertEqual(model.x0_lambdas.shape, (4,))
        self.assertEqual(model.loop_embeds.shape, (2, 64))
        self.assertEqual([w[0] for w in model.window_sizes], [16, 32, 16, 32])

    def test_each_unique_block_runs_once_per_loop(self):
        model = make_model()
        calls = []
        handles = [
            block.register_forward_hook(lambda *args: calls.append(1))
            for block in model.transformer.h
        ]
        try:
            with torch.no_grad():
                model(torch.randint(0, 64, (1, 8)))
        finally:
            for handle in handles:
                handle.remove()
        # Two unique blocks, each executed on both loops.
        self.assertEqual(len(calls), 4)

    def test_loop_embeddings_change_output_and_receive_gradients(self):
        model = make_model()
        x = torch.randint(0, 64, (2, 12))
        with torch.no_grad():
            base_logits = model(x).clone()
            model.loop_embeds[1].add_(0.1)
            changed_logits = model(x)
        self.assertGreater((base_logits - changed_logits).abs().max().item(), 0.0)

        model.zero_grad(set_to_none=True)
        targets = torch.randint(0, 64, (2, 12))
        model(x, targets).backward()
        self.assertIsNotNone(model.loop_embeds.grad)
        for loop_idx in range(model.config.n_loops):
            grad = model.loop_embeds.grad[loop_idx]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0.0)

    def test_float32_init_for_directml_cpu_profile(self):
        # DirectML does not support bfloat16; the local profile initializes all
        # parameters plus rotary tables in float32 on CPU before moving to the GPU.
        torch.manual_seed(5)
        with torch.device("meta"):
            model = GPT(tiny_config())
        model.to_empty(device="cpu")
        model.init_weights(embed_dtype=torch.float32)
        dtypes = {p.dtype for p in model.parameters()} | {model.cos.dtype, model.sin.dtype}
        self.assertEqual(dtypes, {torch.float32})
        x = torch.randint(0, 64, (2, 12))
        y = torch.randint(0, 64, (2, 12))
        loss = model(x, y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"missing gradient for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"non-finite gradient for {name}")

    def test_causality_with_loops_and_mixed_windows(self):
        model = make_model(window_pattern="SL")
        model.eval()
        x = torch.randint(0, 64, (2, 20))
        changed = x.clone()
        changed[:, 10:] = torch.randint(0, 64, (2, 10))
        with torch.no_grad():
            y1 = model(x)
            y2 = model(changed)
        # Future token changes must not affect logits at earlier positions.
        self.assertEqual((y1[:, :10] - y2[:, :10]).abs().max().item(), 0.0)
        self.assertGreater((y1[:, 10:] - y2[:, 10:]).abs().max().item(), 0.0)


class AttentionFallbackTests(unittest.TestCase):
    def test_cpu_fallback_matches_reference_with_gqa_and_window(self):
        torch.manual_seed(3)
        B, T, H, KV, D = 2, 9, 4, 2, 8
        q = torch.randn(B, T, H, D)
        k = torch.randn(B, T, KV, D)
        v = torch.randn(B, T, KV, D)
        window = 4
        out = causal_attention(q, k, v, (window, 0))
        self.assertEqual(out.shape, (B, T, H, D))

        # Float64 reference: query i attends j in [i - window, i].
        q64, k64, v64 = q.double(), k.double(), v.double()
        ref = torch.empty_like(q64)
        for b in range(B):
            for h in range(H):
                kvh = h // (H // KV)
                for i in range(T):
                    lo = max(0, i - window)
                    scores = (q64[b, i, h] @ k64[b, lo:i + 1, kvh].T) / (D ** 0.5)
                    probs = torch.softmax(scores, dim=-1)
                    ref[b, i, h] = probs @ v64[b, lo:i + 1, kvh]
        self.assertLess((out.double() - ref).abs().max().item(), 1e-5)


class LoopedOptimizationTests(unittest.TestCase):
    def test_backward_and_muon_adamw_step_update_shared_and_loop_params(self):
        model = make_model(seed=1)
        optimizer = model.setup_optimizer(
            unembedding_lr=0.01, embedding_lr=0.05, matrix_lr=0.02,
            scalar_lr=0.05, weight_decay=0.01, adam_betas=(0.8, 0.95),
        )
        x = torch.randint(0, 64, (4, 16))
        y = torch.randint(0, 64, (4, 16))
        loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"missing gradient for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"non-finite gradient for {name}")
        for name in [
            "loop_embeds", "resid_lambdas", "x0_lambdas",
            "transformer.h.0.attn.c_q.weight", "transformer.h.1.mlp.c_fc.weight",
            "value_embeds.1.weight",
        ]:
            param = dict(model.named_parameters())[name]
            self.assertGreater(param.grad.norm().item(), 0.0, f"zero gradient for {name}")

        before = {name: param.detach().clone() for name, param in model.named_parameters()}
        optimizer.step()
        model.zero_grad(set_to_none=True)
        changed = [
            name for name, param in model.named_parameters()
            if not torch.equal(param.detach(), before[name])
        ]
        self.assertEqual(len(changed), len(before))

        # A second forward/backward must still work after the stateful step.
        loss2 = model(x, y)
        loss2.backward()
        self.assertTrue(torch.isfinite(loss2))

    def test_tiny_fixed_batch_training_reduces_loss(self):
        torch.manual_seed(7)
        cfg = GPTConfig(
            sequence_len=64, vocab_size=64, n_layer=2, n_loops=2,
            n_head=4, n_kv_head=4, n_embd=64, window_pattern="SL",
        )
        model = GPT(cfg)
        model.init_weights()
        optimizer = model.setup_optimizer(
            unembedding_lr=0.004, embedding_lr=0.6, matrix_lr=0.04,
            scalar_lr=0.5, weight_decay=0.2, adam_betas=(0.8, 0.95),
        )
        x = torch.randint(0, 64, (4, 32))
        y = torch.roll(x, -1, dims=1)
        losses = []
        for _ in range(12):
            loss = model(x, y)
            loss.backward()
            optimizer.step()
            model.zero_grad(set_to_none=True)
            losses.append(loss.item())
        self.assertTrue(all(torch.isfinite(torch.tensor(losses))))
        # Fixed-batch overfit smoke test: full looped forward/backward + optimizer.
        self.assertLess(losses[-1], losses[0] * 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
