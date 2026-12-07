# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed native uploads and captured request metadata for MiMo text forwards."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.sampling import ERROR, RUNNING, DeviceRequestState
from hyperflare_recipes.components.token_state import PreparedTokenState

from .pool import PAGE_TOKENS
from .state import DecoderMetadata


@dataclass(frozen=True)
class BatchInputs:
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor

    @classmethod
    def allocate(cls, tokens, blocks, device, *, capacity=4):
        if any(type(value) is not int or value <= 0 for value in (tokens, blocks)):
            raise ValueError("MiMo upload capacities require positive token and page counts")
        # Graph inputs survive the preparation transient pool into capture and
        # serving, so their storage is persistent-backed.
        from ignition.preparation.persistent import persistent_zeros

        def zeros(shape, dtype=torch.int32):
            return persistent_zeros(shape, dtype, device)
        return cls(
            zeros((capacity, 8), torch.int64),
            torch.full((capacity,), -1, dtype=torch.int32, device=device),
            zeros(capacity, torch.int64),
            zeros(1, torch.int32),
            zeros(capacity, torch.int32),
            zeros(tokens, torch.int64),
            torch.full((capacity, blocks), -1, dtype=torch.int32, device=device),
            zeros(capacity, torch.int32),
        )

    def buffers(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedBatch:
    """Map request slots to packed metadata inside a MiMo graph.

    Rust uploads prefill spans and request identities to every rank. Decode
    gathers pending tokens and positions from replicated GPU state. Validation
    precedes persistent model-state writes. Invalid or stale rows contribute no
    tokens or cache addresses. Recipes compile these tensor operations together
    with the forward.
    """

    def __init__(self, inputs, requests: DeviceRequestState, metadata: DecoderMetadata, *, mode,
                 shard: TensorParallelShard, pool, verification_width=1, target_token_capacity=None,
                 input_vocabulary=None, validate_prefill=None, page_tokens=PAGE_TOKENS, buffers=None):
        self.inputs, self.requests, self.metadata, self.shard = inputs, requests, metadata, shard
        self.rows, self.tokens, self.mode = metadata.starts.numel(), metadata.token_ids.numel(), mode
        self.sample_count = metadata.sample_indices.numel()
        self.max_query_tokens = metadata.max_query_tokens
        if mode not in ("prefill", "decode") or mode == "prefill" and self.rows != 1:
            raise ValueError("MiMo prefill requires one packed sequence")
        self.pool = pool
        self.page_tokens = page_tokens
        self.verification_width = verification_width
        self.target_token_capacity = (self.rows * verification_width if target_token_capacity is None
                                      else target_token_capacity)
        if not self.rows <= self.target_token_capacity <= self.rows * verification_width:
            raise ValueError("target token capacity must fit the request rows and verification width")
        self.input_vocabulary = requests.vocab_size if input_vocabulary is None else input_vocabulary
        self.validate_prefill = validate_prefill
        device, capacity = metadata.token_ids.device, requests.capacity
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)
        self.validation_input = zeros((1, max(8, 2 * capacity)), torch.bfloat16)
        self.validation_sum = zeros(self.validation_input.shape, torch.bfloat16)
        self.token_state = PreparedTokenState(
            requests,
            metadata.token_ids,
            metadata.query_start_loc,
            inputs.row_slot_ids[: self.rows],
            inputs.row_generations[: self.rows],
            inputs.live_rows,
            buffers=buffers,
        )
        self.token_state.prepare()
        self.token_state.functional()

    def functional(self):
        """Return validation and packed metadata as local forward values."""
        if self.metadata is not None:
            self.metadata = self.validation_input = self.validation_sum = None
        return self

    def validate(self):
        b, r = self.inputs, self.requests
        device = r.generation.device
        row_ids = torch.arange(self.rows, device=device)
        slot_ids = torch.arange(r.capacity, device=device)
        block_ids = torch.arange(b.page_tables.shape[1], device=device)
        slots = b.row_slot_ids[: self.rows].long()
        safe = slots.clamp(0, r.capacity - 1)
        resident = (row_ids < b.live_rows) & (slots >= 0) & (slots < r.capacity)
        resident &= b.row_generations[: self.rows] == r.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill" or self.verification_width > 1
            else torch.ones_like(safe)
        )
        position = r.consumed_tokens[safe]
        end = position + lengths
        capacity = self.tokens if self.mode == "prefill" else self.verification_width
        valid = ~duplicate & (b.live_rows <= self.rows) & (lengths > 0) & (lengths <= capacity)
        if self.mode == "decode":
            offered = torch.where(resident & (r.status[safe] == RUNNING), lengths, 0)
            valid &= offered.sum() <= self.target_token_capacity
        valid &= (position >= 0) & (end <= b.page_tables.shape[1] * self.page_tokens)
        pages = b.page_tables[safe]
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= (end[:, None] + self.page_tokens - 1) // self.page_tokens)
        ).all(1)
        state = b.request_state_rows[safe, 0]
        valid &= (state > 0) & (state < self.pool.memory_capacity[0])
        pending, tokens = r.pending_token[safe], b.token_ids[: self.tokens]
        if self.mode == "prefill":
            offsets = torch.arange(self.tokens, device=device)
            invalid = ((tokens < 0) | (tokens >= self.input_vocabulary)) & (offsets < lengths[0])
            valid &= (pending < 0) & ~invalid.any()
            if self.validate_prefill is not None:
                valid &= self.validate_prefill(tokens, lengths)
        else:
            valid &= (pending >= 0) & (pending < r.vocab_size)
        present = resident & (r.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        present_slots = ((slot_ids[:, None] == slots[None, :]) & present[None, :]).any(1)
        validation = torch.zeros((1, max(8, 2 * r.capacity)), dtype=torch.bfloat16, device=device)
        validation[0, :r.capacity].copy_(bad_slots)
        validation[0, r.capacity:2 * r.capacity].copy_(present_slots)
        return validation, present_slots

    def begin(self, totals, *, present):
        b, r, t = self.inputs, self.requests, self.token_state
        participants = totals[0, r.capacity : 2 * r.capacity]
        bad = present & (
            (totals[0, : r.capacity] > 0) | ((participants > 0) & (participants < self.shard.world_size))
        )
        r.status.copy_(torch.where(bad, ERROR, r.status))
        r.error_code.copy_(torch.where(bad, 32, r.error_code))
        pending_tokens, positions, _, active = t.gather()
        active = active.bool()
        slots = b.row_slot_ids[: self.rows].long().clamp(0, r.capacity - 1)
        lengths = (b.query_lengths[: self.rows] if self.mode == "prefill"
                   else torch.ones((self.rows,), dtype=torch.int32, device=r.generation.device))
        lengths = torch.where(active, lengths, 0)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        offsets = torch.arange(self.tokens, device=r.generation.device)
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=self.rows - 1)
        live = offsets < ends[-1]
        pages = torch.where(active[:, None], b.page_tables[slots], -1)
        tokens = b.token_ids[:self.tokens] if self.mode == "prefill" else pending_tokens[request]
        metadata = DecoderMetadata.allocate(self.tokens, self.rows, b.page_tables.shape[1], r.generation.device,
            samples=self.sample_count, max_query_tokens=self.max_query_tokens)
        metadata.token_ids.copy_(torch.where(live, tokens, 0))
        metadata.sample_indices.copy_((ends - 1).clamp(min=0).to(torch.int64).expand(self.sample_count))
        metadata.query_start_loc.copy_(torch.cat((torch.zeros(1, dtype=torch.int32, device=ends.device), ends)))
        metadata.state_rows.copy_(torch.where(active, b.request_state_rows[slots, 0], 0))
        metadata.starts.copy_(positions)
        metadata.lengths.copy_(lengths)
        metadata.requests.copy_(request)
        metadata.positions.copy_(torch.where(live, positions[request] + offsets - starts[request], -1))
        metadata.page_table.copy_(pages)
        # Single-row spans share the request page table with every token row, so
        # the allocation's expand view already holds the values.
        if self.rows != 1:
            metadata.token_page_table.copy_(pages[request])
        metadata.live_counts.copy_(torch.cat((ends[-1:], b.live_rows.clamp(0, self.rows))))
        return metadata

    def finish(self, metadata):
        self.token_state.consume(metadata.token_ids, metadata.query_start_loc)
