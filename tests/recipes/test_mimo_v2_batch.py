# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo request admission matches the shared packed batch field for field."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mimo_v2.batch import BatchInputs, PreparedBatch
from hyperflare_recipes.recipes.mimo_v2.state import DecoderMetadata

VOCABULARY = 152576


class FakeTokenState:
    """CPU replication of the prepared token state's gather and consume semantics.

    `_gather` reads each row's slot once and stores the slot's pending token,
    consumed position, and a live flag when the row is within the live count,
    the epoch matches, and the request is running.
    """

    def __init__(self, requests, token_ids, cu_seqlens, row_slot_ids, row_generations, live_rows, *, buffers=None):
        self.state = requests
        self.rows = (row_slot_ids, row_generations, live_rows)
        self._prepared = True

    def prepare(self):
        pass

    def functional(self, *, dynamic_inputs=False):
        return self

    def gather(self, *operands):
        row_slot_ids, row_generations, live_rows = self.rows
        device = self.state.generation.device
        rows = row_slot_ids.numel()
        slots = row_slot_ids.long()
        safe = slots.clamp(0, self.state.capacity - 1)
        valid = (torch.arange(rows, device=device) < live_rows) & (slots >= 0) & (slots < self.state.capacity)
        valid &= self.state.generation[safe] == row_generations
        valid &= self.state.status[safe] == 1
        pending = torch.where(valid, self.state.pending_token[safe], torch.full_like(slots, -1))
        positions = torch.where(valid, self.state.consumed_tokens[safe], torch.zeros_like(slots))
        active = valid.to(torch.int32)
        return pending, positions, None, active

    def consume(self, token_ids=None, cu_seqlens=None, **kwargs):
        self.consumed = (token_ids, cu_seqlens)


def batch(mode, rows, tokens=8, blocks=4, *, slots=4, batch_type="recipe", page_tokens=128,
          verification_width=1, target_token_capacity=None):
    """One prepared batch over CPU state: the recipe type by default, or the shared type."""
    device = "cpu"
    requests = SimpleNamespace(
        generation=torch.zeros(slots, dtype=torch.int64),
        status=torch.zeros(slots, dtype=torch.int32),
        error_code=torch.zeros(slots, dtype=torch.int32),
        consumed_tokens=torch.zeros(slots, dtype=torch.int64),
        pending_token=torch.full((slots,), -1, dtype=torch.int64),
        capacity=slots,
        vocab_size=VOCABULARY,
    )
    inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
    metadata = DecoderMetadata.allocate(tokens, rows, blocks, device)
    shard = TensorParallelShard(0, 2)
    pool = SimpleNamespace(memory_capacity=torch.tensor((16, 64), dtype=torch.int64))
    if batch_type == "shared":
        from hyperflare_recipes.components.paged_batch import Metadata, PreparedBatch as shared

        batch_type = shared
        metadata = Metadata.allocate(tokens, rows, blocks, device)
    else:
        batch_type = PreparedBatch
    with pytest.MonkeyPatch.context() as patched:
        import hyperflare_recipes.components.paged_batch as shared_module
        import hyperflare_recipes.recipes.mimo_v2.batch as recipe_module

        patched.setattr(shared_module, "PreparedTokenState", FakeTokenState)
        patched.setattr(recipe_module, "PreparedTokenState", FakeTokenState)
        prepared = batch_type(inputs, requests, metadata, mode=mode, shard=shard, pool=pool,
            page_tokens=page_tokens, verification_width=verification_width,
            target_token_capacity=target_token_capacity)
    prepared.requests, prepared.inputs = requests, inputs
    return prepared


def assert_same_metadata(recipe_metadata, shared_metadata):
    """Every packed field matches between the recipe and shared batch."""
    for name in recipe_metadata.__dataclass_fields__:
        recipe_value, shared_value = getattr(recipe_metadata, name), getattr(shared_metadata, name)
        if isinstance(recipe_value, torch.Tensor):
            assert torch.equal(recipe_value, shared_value), name
        else:
            assert recipe_value == shared_value, name


def admit(batch, row, slot, epoch, consumed, *, status=1, pending=-1):
    batch.inputs.row_slot_ids[row] = slot
    batch.inputs.row_generations[row] = epoch
    batch.requests.generation[slot] = epoch
    batch.requests.status[slot] = status
    batch.requests.consumed_tokens[slot] = consumed
    batch.requests.pending_token[slot] = pending


def test_decode_admission_matches_shared_batch():
    """Validated decode rows pack identical metadata through both batch types."""
    recipe, shared = batch("decode", 2), batch("decode", 2)
    for prepared in (recipe, shared):
        admit(prepared, 0, 1, 7, 12, pending=5)
        admit(prepared, 1, 3, 7, 40, pending=9)
        prepared.inputs.live_rows[0] = 2
        prepared.inputs.page_tables[1] = 0
        prepared.inputs.page_tables[3] = 1
        prepared.inputs.request_state_rows[1, 0] = 1
        prepared.inputs.request_state_rows[3, 0] = 3
    for prepared in (recipe, shared):
        prepared.functional()
        validation, present = prepared.validate()
        prepared.began = prepared.begin(validation * 2, present=present)
    assert_same_metadata(recipe.began, shared.began)
    # Each live row packs one token at its consumed offset; the rest stay absent.
    assert recipe.began.positions.tolist() == [12, 40, -1, -1, -1, -1, -1, -1]


def test_prefill_admission_matches_shared_batch():
    """Single-sequence prefill packs identical token spans through both types."""
    recipe, shared = batch("prefill", 1), batch("prefill", 1)
    for prepared in (recipe, shared):
        admit(prepared, 0, 2, 3, 5, pending=-1)
        prepared.inputs.live_rows[0] = 1
        prepared.inputs.query_lengths[0] = 6
        prepared.inputs.token_ids[:6] = torch.arange(6)
        prepared.inputs.page_tables[2, :2] = torch.tensor((0, 1))
        prepared.inputs.request_state_rows[2, 0] = 2
    for prepared in (recipe, shared):
        prepared.functional()
        validation, present = prepared.validate()
        prepared.began = prepared.begin(validation * 2, present=present)
    assert_same_metadata(recipe.began, shared.began)
    assert recipe.began.live_counts.tolist() == [6, 1]


def test_inactive_and_stale_rows_contribute_nothing():
    """Rows that fail admission or lag their epoch are excluded identically."""
    recipe, shared = batch("decode", 3, slots=4), batch("decode", 3, slots=4)
    for prepared in (recipe, shared):
        admit(prepared, 0, 0, 7, 10, pending=4)          # valid row
        admit(prepared, 1, 1, 9, 10, pending=4)          # stale epoch
        admit(prepared, 2, 2, 7, 10, status=3, pending=4)  # not running
        prepared.inputs.live_rows[0] = 3
        prepared.inputs.page_tables[0] = 0
        for slot in range(3):
            prepared.inputs.request_state_rows[slot, 0] = slot + 1
    for prepared in (recipe, shared):
        prepared.functional()
        validation, present = prepared.validate()
        prepared.began = prepared.begin(validation * 2, present=present)
    assert_same_metadata(recipe.began, shared.began)
    # Only the valid row contributes tokens; the others keep absent positions.
    assert recipe.began.positions.tolist() == [10, -1, -1, -1, -1, -1, -1, -1]
    assert recipe.began.state_rows.tolist() == [1, 0, 0]


def test_out_of_range_pages_and_tokens_are_rejected():
    """Page-table and token-range violations mark the same slots in both types."""
    recipe, shared = batch("decode", 2, slots=4), batch("decode", 2, slots=4)
    for prepared in (recipe, shared):
        admit(prepared, 0, 0, 7, 10, pending=4)
        admit(prepared, 1, 1, 7, 10, pending=4)
        prepared.inputs.live_rows[0] = 2
        prepared.inputs.request_state_rows[0, 0] = 1
        prepared.inputs.request_state_rows[1, 0] = 2
        # The second row's page table references an absent page.
        prepared.inputs.page_tables[1] = -1
        prepared.inputs.page_tables[1, 0] = 999
    for prepared in (recipe, shared):
        prepared.functional()
        validation, present = prepared.validate()
        prepared.marked = validation.clone()
        prepared.began = prepared.begin(validation * 2, present=present)
    assert torch.equal(recipe.marked, shared.marked)
    assert recipe.marked[0, 1].item() != 0
    assert_same_metadata(recipe.began, shared.began)


def test_rank_participation_mismatch_fails_the_request():
    """Partial cross-rank agreement marks the request in both types."""
    recipe, shared = batch("decode", 1, slots=4), batch("decode", 1, slots=4)
    for prepared in (recipe, shared):
        admit(prepared, 0, 0, 7, 10, pending=4)
        prepared.inputs.live_rows[0] = 1
        prepared.inputs.request_state_rows[0, 0] = 1
    for prepared in (recipe, shared):
        prepared.functional()
        validation, present = prepared.validate()
        # A sum of one from two ranks marks the slot without a full disagreement.
        prepared.began = prepared.begin(validation + torch.tensor([[0., 1., 0., 0., 0., 0., 0., 0.]]), present=present)
    assert recipe.requests.status[0].item() == shared.requests.status[0].item()
    assert recipe.requests.error_code[0].item() == shared.requests.error_code[0].item() == 32
    assert_same_metadata(recipe.began, shared.began)


def test_finish_consumes_the_packed_span():
    """The token state consumes each request's committed tokens once."""
    prepared = batch("decode", 1)
    admit(prepared, 0, 1, 7, 10, pending=4)
    prepared.inputs.live_rows[0] = 1
    prepared.inputs.request_state_rows[0, 0] = 1
    prepared.functional()
    validation, present = prepared.validate()
    metadata = prepared.begin(validation * 2, present=present)
    prepared.finish(metadata)
    token_ids, cu = prepared.token_state.consumed
    assert torch.equal(token_ids, metadata.token_ids)
    assert torch.equal(cu, metadata.query_start_loc)
