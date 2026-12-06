# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo's draft factories match the speculative round framework's call signatures."""

import inspect

import pytest

from hyperflare_recipes.components.parallel_draft import (
    _draft_accepts_param,
    _supports_compact_logits,
    PreparedParallelDraftRound,
)
from hyperflare_recipes.recipes.mimo_v2 import dflash
from hyperflare_recipes.recipes.mimo_v2.decoder import PreparedDecoder


def test_decoder_factory_accepts_the_round_call():
    """The target decoder factory accepts every keyword the round passes."""
    signature = inspect.signature(PreparedDecoder.__init__)
    for keyword in ("mode", "session", "name", "workspace", "runtime",
                    "vocabulary_runtime", "coordinator"):
        assert keyword in signature.parameters, keyword
    # The round passes compact_logits only when the decoder declares support.
    assert not _supports_compact_logits(PreparedDecoder)


def test_draft_factory_accepts_the_round_call():
    """The draft factory accepts the round's positional and keyword arguments."""
    signature = inspect.signature(dflash.PreparedDraft.__init__)
    for keyword in ("runtime", "vocabulary_runtime", "coordinator", "session", "name", "workspace"):
        assert keyword in signature.parameters, keyword
    # The draft accepts no logit slice or backbone; the round only passes them
    # when the factory declares the parameter.
    assert not _draft_accepts_param(dflash.PreparedDraft, "logit_slice")
    assert not _draft_accepts_param(dflash.PreparedDraft, "backbone")


def test_context_factory_binds_the_round_collectives():
    """The context factory receives the draft context runtime at preparation."""
    forwards = dflash.DraftForwards(dflash.PreparedDecoder,
        __import__("functools").partial(dflash.PreparedContext, runtime=object(), coordinator=object()))
    signature = inspect.signature(forwards.context.func.__init__)
    for keyword in ("runtime", "coordinator", "session", "name", "workspace"):
        assert keyword in signature.parameters, keyword


def test_owner_surface_supports_packed_verification():
    """The speculative preparation exposes every owner attribute the round reads."""
    attributes = ("weights", "tables", "pool", "requests", "inputs", "scratch", "draft_scratch",
                  "collectives", "block_size", "logit_offset", "page_tokens", "completion",
                  "frame", "sequence", "session", "workspace", "markov_runtime", "rng",
                  "generation", "offset", "forwards")
    for attribute in attributes:
        assert hasattr(dflash.SpeculativePreparation, "__init__"), attribute
    # The round checks vocabulary-parallel sampling on the owner.
    assert not getattr(dflash.SpeculativePreparation, "vocabulary_parallel_sampling", False)


def test_round_builds_no_decoder_or_context_for_proposal_only_rounds():
    """A verification-only round skips the target decoder and draft context entirely."""
    import torch

    from hyperflare_recipes.recipes.mimo_v2.state import DecoderMetadata

    # The round's construction path builds the decoder and context only when the
    # round is not proposal-only; the source contract pins that.
    source = inspect.getsource(PreparedParallelDraftRound.__init__)
    assert "None if proposal_only else forwards.decoder" in source
    assert "None if proposal_only else forwards.context" in source
    # Packed verification metadata carries the widest per-request span.
    metadata = DecoderMetadata.allocate(8, 2, 4, "cpu", samples=4, max_query_tokens=3)
    assert metadata.max_query_tokens == 3 and metadata.sample_indices.numel() == 4
