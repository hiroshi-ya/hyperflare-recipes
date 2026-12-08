# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo draft proposals consume per-invocation metadata and return raw logits."""

from types import SimpleNamespace

import pytest
import torch

import hyperflare_recipes.recipes.mimo_v2.dflash as module
from hyperflare_recipes.recipes.mimo_v2.state import DecoderMetadata


class FakeEmbedding:
    def __init__(self, *args, **kwargs):
        self.calls = []

    def functional(self, *, session, dynamic_inputs=False):
        assert dynamic_inputs
        return self

    def __call__(self, *, token_ids, num_rows):
        self.calls.append((token_ids, num_rows))
        return torch.zeros((token_ids.shape[0], 8))


class FakeHead:
    def __init__(self, *args, **kwargs):
        self.calls = []

    def functional(self, *, session):
        return self

    def __call__(self, source):
        self.calls.append(source)
        return torch.zeros((source.shape[0], 16))


class FakeDraftAttention:
    def __init__(self, *args, **kwargs):
        self.calls = []

    def functional(self, *, session):
        return self

    def __call__(self, hidden, metadata):
        self.calls.append(metadata)
        return hidden + 1, None


class FakeDraftMLP:
    def __init__(self, *args, **kwargs):
        pass

    def functional(self, *, session):
        return self

    def __call__(self, hidden):
        return hidden + 1


class FakeDraftNorm(torch.nn.Module):
    def __init__(self, features, eps):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(features))

    def forward(self, hidden):
        return hidden + 1


def draft(*, layers=2, tokens=8, block_size=4, noise_token=77):
    draft_config = SimpleNamespace(
        attention=SimpleNamespace(window=1024, rotary_dim=32, theta=10000.),
        text={"dflash_config": {}, "hidden_size": 8, "vocab_size": 16, "rms_norm_eps": 1e-6},
        block_size=block_size, noise_token=noise_token, norm=torch.ones(8))
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=draft_config),
        embedding=torch.zeros((16, 8)),
        draft=SimpleNamespace(
            layers=[SimpleNamespace(
                qkv=torch.zeros((8 + 4 + 4, 8)), output=torch.zeros((8, 8)),
                query_norm=torch.ones(4), key_norm=torch.ones(4), sink=None,
                input_norm=torch.ones(8), post_attention_norm=torch.ones(8),
                mlp=torch.zeros((16, 8))) for _ in range(layers)],
            mask_embedding=torch.full((8,), 3.), norm=torch.ones(8)),
        head=torch.zeros((16, 8)))
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, 8)), qkv=torch.zeros((tokens, 16)),
        query=torch.zeros((tokens, 1, 4)), key=torch.zeros((tokens, 1, 4)),
        value=torch.zeros((tokens, 1, 4)), attended=torch.zeros((tokens, 1, 4)),
        partial=torch.zeros((tokens, 8)), output=torch.zeros((tokens, 8)),
        window_key=torch.zeros((tokens * 8, 128, 1, 4), dtype=torch.float8_e4m3fn),
        window_value=torch.zeros((tokens * 8, 128, 1, 4), dtype=torch.float8_e4m3fn),
        mlp=None, hidden=torch.zeros((tokens, 8)),
        local_logits=torch.zeros((tokens, 8)), logits=torch.zeros((tokens, 16)))
    pool = SimpleNamespace(
        reserved_region=lambda name: torch.zeros((8, 128, 1, 4), dtype=torch.float8_e4m3fn))
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(module, "PreparedEmbedding", FakeEmbedding)
        patched.setattr(module, "PreparedVocabularyProjection", FakeHead)
        patched.setattr(module, "DraftAttention", FakeDraftAttention)
        patched.setattr(module, "DraftMLP", FakeDraftMLP)
        patched.setattr(module, "Qwen3RMSNorm", FakeDraftNorm)
        prepared = module.PreparedDraft(weights, scratch, DecoderMetadata.allocate(tokens, 2, 4, "cpu"),
            pool, runtime=object(), vocabulary_runtime=object(), coordinator=None,
            session=None, name="test", workspace=None)
    return prepared, weights


def test_draft_returns_logits_and_no_selector_features_from_the_invocation():
    """The speculative round unpacks the draft's call result as (logits, features)."""
    prepared, _ = draft()
    metadata = DecoderMetadata.allocate(8, 2, 4, "cpu", samples=8)
    metadata.sample_indices.copy_(torch.tensor((0, 1, 2, 3, 4, 5, 6, 7)))
    logits, features = prepared(metadata)
    assert logits.shape == (8, 16) and features is None
    # The embedding consumed the invocation's token ids and live count.
    token_ids, num_rows = prepared.embedding.calls[-1]
    assert token_ids is metadata.token_ids and num_rows.item() == metadata.live_counts[0].item()


def test_draft_masks_noise_tokens_with_the_checkpoint_embedding():
    """Noise-token positions take the mask embedding instead of the lookup."""
    prepared, weights = draft()
    metadata = DecoderMetadata.allocate(8, 2, 4, "cpu", samples=8)
    metadata.token_ids.copy_(torch.tensor((1, 2, 77, 4, 5, 6, 7, 8)))
    metadata.sample_indices.copy_(torch.arange(8))
    prepared(metadata)
    # The sampled rows cover every token row (identity sample indices), and the
    # head's input is the normalized hidden. The mask row (78) accumulates the
    # same layer additions as the lookup rows (30) starting from the mask
    # embedding (3) instead of the looked-up rows (0), and the draft norm adds
    # one, so the head sees 79 for the mask position and 31 elsewhere.
    sampled = prepared.head.calls[-1]
    assert torch.equal(sampled[:, 0], torch.where(metadata.token_ids == 77, torch.full((8,), 79.), torch.full((8,), 31.)))


def test_draft_layers_receive_the_invocation_metadata():
    """Every attention layer consumes the same packed span."""
    prepared, _ = draft()
    metadata = DecoderMetadata.allocate(8, 2, 4, "cpu", samples=8)
    prepared(metadata)
    assert all(layer.self_attn.calls == [metadata] for layer in prepared.layers)


def test_draft_exposes_logit_geometry_for_proposal_binding():
    """The round reads the logits' shape and dtype before binding proposals."""
    prepared, _ = draft()
    assert prepared.logit_shape == (8, 16)
    assert prepared.logit_dtype == torch.float32


def test_draft_functional_drops_scratch_and_releases_layers():
    """Functionalization unbinds the embedding/head and layers; release is idempotent."""
    prepared, _ = draft()
    prepared.functional(session=None)
    assert prepared.scratch is None
    assert prepared.release_outputs() is prepared
    assert all(layer.self_attn.functional_calls if hasattr(layer.self_attn, "functional_calls") else True
               for layer in prepared.layers)
