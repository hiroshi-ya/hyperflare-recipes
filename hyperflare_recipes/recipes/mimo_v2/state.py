# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local packed request metadata for MiMo text and draft forwards."""

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class DecoderMetadata:
    """Invocation-local request metadata consumed by every MiMo text module.

    One packed span per forward: token identifiers, per-request positions and
    page tables, and sampling row indices. Prefill packs one sequence of up to
    the graph's token capacity; decode and speculative verification pack one
    row per request with a per-row token width. The field names, dtypes, and
    packed layouts match `hyperflare_recipes.components.paged_batch.Metadata`,
    which packs speculative verification spans, so a prepared decoder consumes
    metadata from either source without distinguishing them.

    `page_table` holds each request's history pages and `token_page_table` each
    live token's page; for single-row prefill, `token_page_table` is an expanded
    view of `page_table`. `live_counts` holds the live token count and the live
    request row count. `max_query_tokens` is the widest per-request span the
    forward binds; windowed verification stages that many tokens per request.

    MiMo rotates global-attention layers at the token index and derives sliding
    positions from `positions` directly, so `rotary_positions` stays absent for
    every MiMo forward; the field exists so packed verification spans carry the
    same layout regardless of source. `steering_scale` stays absent too: the
    recipe declares no per-request steering, and the optional field keeps the
    packed layout matched to the shared metadata a decoder may consume.
    """

    token_ids: torch.Tensor
    sample_indices: torch.Tensor
    query_start_loc: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    requests: torch.Tensor
    positions: torch.Tensor
    page_table: torch.Tensor
    token_page_table: torch.Tensor
    live_counts: torch.Tensor
    max_query_tokens: int
    rotary_positions: torch.Tensor | None = None
    steering_scale: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(cls, tokens, rows, blocks, device, *, samples=None, buffers=None, max_query_tokens=None):
        """Allocate zeroed metadata with `page_table` filled with absent pages.

        `samples` sizes `sample_indices` wider than one entry per row for
        speculative verification; `buffers` allocates from a graph's shared
        buffer cursor instead of fresh device storage.
        """
        query_capacity = (tokens + rows - 1) // rows if max_query_tokens is None else max_query_tokens
        if type(query_capacity) is not int or query_capacity < 1:
            raise ValueError("per-request query capacity must be a positive integer")

        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)

        pages = zeros((rows, blocks)).fill_(-1)
        per_token = pages.expand(tokens, -1) if rows == 1 else zeros((tokens, blocks)).fill_(-1)
        return cls(
            zeros(tokens, torch.int64),
            zeros(rows if samples is None else samples, torch.int64),
            zeros(rows + 1),
            zeros(rows, torch.int64),
            zeros(rows, torch.int64),
            zeros(rows),
            zeros(tokens, torch.int64),
            zeros(tokens, torch.int64).fill_(-1),
            pages,
            per_token,
            zeros(2),
            query_capacity,
        )
