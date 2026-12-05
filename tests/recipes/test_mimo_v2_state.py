# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo request metadata allocation and packed-verification interchange."""

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata as SharedMetadata
from hyperflare_recipes.recipes.mimo_v2.state import DecoderMetadata


def test_allocate_matches_packed_shared_metadata_layout():
    """DecoderMetadata fields match the shared packed metadata a decoder consumes."""
    recipe = DecoderMetadata.allocate(16, 4, 8, "cpu", samples=8)
    shared = SharedMetadata.allocate(16, 4, 8, "cpu", samples=8)
    assert tuple(recipe.__dataclass_fields__) == tuple(shared.__dataclass_fields__)
    for name in recipe.__dataclass_fields__:
        recipe_value, shared_value = getattr(recipe, name), getattr(shared, name)
        if isinstance(recipe_value, torch.Tensor):
            assert recipe_value.dtype == shared_value.dtype, name
            assert recipe_value.shape == shared_value.shape, name
        else:
            assert recipe_value == shared_value, name
    # Absent pages are -1, live positions are -1, and sample rows expand over rows.
    assert (recipe.page_table == -1).all()
    assert (recipe.positions == -1).all()
    assert recipe.sample_indices.numel() == 8
    # Single-row metadata shares one page table between rows and tokens.
    single = DecoderMetadata.allocate(16, 1, 8, "cpu")
    assert single.token_page_table.data_ptr() == single.page_table.data_ptr()
    assert single.token_page_table.shape == (16, 8)


def test_allocate_rejects_invalid_query_capacity():
    with pytest.raises(ValueError, match="positive integer"):
        DecoderMetadata.allocate(16, 4, 8, "cpu", max_query_tokens=0)


def test_allocate_widest_per_request_span_binds_verification_width():
    """Decode metadata carries the widest per-request span a forward binds."""
    metadata = DecoderMetadata.allocate(8, 4, 8, "cpu", samples=16, max_query_tokens=3)
    assert metadata.max_query_tokens == 3
    assert metadata.sample_indices.numel() == 16
