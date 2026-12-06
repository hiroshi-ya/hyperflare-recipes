# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo's resume, maintenance, and vision paths satisfy the prepared-forward contract."""

import inspect

import torch

from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.recipes.mimo_v2.vision_state import PreparedVisionGeneration


def test_resume_owns_its_lifecycle_without_decoder_state():
    """The shared resume functionalizes its state and never touches a decoder."""
    source = inspect.getsource(PreparedResume)
    # Resume samples from the continuation pool's saved hidden rows, not from a
    # decoder's per-call outputs, so it carries no release_outputs protocol.
    assert "release_outputs" not in source
    assert ".functional(session=session)" in source
    assert "pool.last_hidden" in source


def test_maintenance_owns_its_lifecycle_without_decoder_state():
    """The shared maintenance transfers state through the pool layout alone."""
    source = inspect.getsource(PreparedMaintenance)
    assert "release_outputs" not in source
    assert "pool.layout.regions" in source


def test_vision_generation_validates_uploads_before_the_encoder_call():
    """The vision wrapper reads only native upload buffers, which are graph inputs."""
    source = inspect.getsource(PreparedVisionGeneration)
    # The generation copies validated uploads into the encoder's persistent input
    # copies before the call; no packed request metadata or decoder state flows
    # through it.
    assert "metadata" not in source.replace("vision_metadata", "")
    assert "release_outputs" not in source
    assert "vision_pixel_values" in source


def test_vision_generation_exposes_an_encoder_call_contract():
    """The wrapper invokes its encoder and publishes validated features."""
    signature = inspect.signature(PreparedVisionGeneration.__init__)
    for parameter in ("encoder", "state", "completion", "frame", "sequence"):
        assert parameter in signature.parameters, parameter
    call_source = inspect.getsource(PreparedVisionGeneration.__call__)
    assert "self.publish(" in call_source
