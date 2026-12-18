# SPDX-License-Identifier: Apache-2.0
"""CPU tests for persistent scratch buffers in the probabilistic rejection path."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from vllm_ascend.ops.triton.spec_decode import resample as resample_mod
from vllm_ascend.worker.v2.spec_decode import rejection_sampler_utils as utils


class _FakeKernel:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            self.fn(grid, *args, **kwargs)

        return launch


def _rejection_inputs(draft_logits_cache=None):
    return dict(
        target_logits=torch.zeros(2, 32),
        draft_logits_cache=draft_logits_cache,
        draft_sampled=torch.zeros(2, dtype=torch.int64),
        cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
        pos=torch.arange(2, dtype=torch.int32),
        idx_mapping=torch.zeros(1, dtype=torch.int32),
        expanded_idx_mapping=torch.zeros(2, dtype=torch.int32),
        expanded_local_pos=torch.arange(2, dtype=torch.int32),
        temperature=torch.ones(1),
        seed=torch.zeros(1, dtype=torch.int64),
        num_speculative_steps=1,
    )


def test_probabilistic_rejection_pools_internal_scratch(monkeypatch):
    monkeypatch.setattr(
        utils,
        "triton",
        SimpleNamespace(
            cdiv=utils.triton.cdiv,
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        ),
    )
    stats_kernel = _FakeKernel(lambda *a, **k: None)
    verify_kernel = _FakeKernel(lambda *a, **k: None)
    resample_mock = MagicMock()
    monkeypatch.setattr(utils, "_compute_block_stats_kernel", stats_kernel)
    monkeypatch.setattr(utils, "_probabilistic_rejection_kernel", verify_kernel)
    monkeypatch.setattr(utils, "resample", resample_mock)
    monkeypatch.setattr(utils, "_PERSISTENT_BUFFERS_DISABLED", False)
    utils._SCRATCH_BUFFERS.clear()

    inputs = _rejection_inputs()
    sampled1, num_sampled1 = utils.rejection_sample(**inputs, use_entropy_verify=False)
    sampled2, num_sampled2 = utils.rejection_sample(**inputs, use_entropy_verify=False)
    assert sampled1 is not sampled2
    assert num_sampled1 is not num_sampled2
    first_stats = stats_kernel.calls[0][1]
    second_stats = stats_kernel.calls[1][1]
    for index in (0, 2, 4):
        assert first_stats[index] is second_stats[index]
    # No draft logits: draft stats reuse the target buffers, are never read,
    # and no separate draft scratch tensors are allocated.
    assert first_stats[6] is first_stats[2]
    assert first_stats[8] is first_stats[4]
    first_verify = verify_kernel.calls[0][1]
    second_verify = verify_kernel.calls[1][1]
    assert first_verify[3] is second_verify[3]
    assert first_verify[4] is second_verify[4]

    # With draft logits, draft-local scratch is pooled under its own key.
    draft_inputs = _rejection_inputs(draft_logits_cache=torch.zeros(1, 1, 32))
    utils.rejection_sample(**draft_inputs, use_entropy_verify=False)
    utils.rejection_sample(**draft_inputs, use_entropy_verify=False)
    draft_first = stats_kernel.calls[2][1]
    draft_second = stats_kernel.calls[3][1]
    assert draft_first[6] is draft_second[6]
    assert draft_first[8] is draft_second[8]
    assert draft_first[6] is not draft_first[2]
    assert draft_first[8] is not draft_first[4]

    # Rollback: fresh internal scratch buffers every call.
    monkeypatch.setattr(utils, "_PERSISTENT_BUFFERS_DISABLED", True)
    utils.rejection_sample(**inputs, use_entropy_verify=False)
    utils.rejection_sample(**inputs, use_entropy_verify=False)
    fresh_a = stats_kernel.calls[4][1]
    fresh_b = stats_kernel.calls[5][1]
    assert fresh_a[0] is not fresh_b[0]
    assert fresh_a[2] is not fresh_b[2]
    assert fresh_a[0] is not first_stats[0]


def test_probabilistic_rejection_pools_entropy_partials(monkeypatch):
    monkeypatch.setattr(
        utils,
        "triton",
        SimpleNamespace(
            cdiv=utils.triton.cdiv,
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        ),
    )
    stats_kernel = _FakeKernel(lambda *a, **k: None)
    entropy_kernel = _FakeKernel(lambda *a, **k: None)
    verify_kernel = _FakeKernel(lambda *a, **k: None)
    monkeypatch.setattr(utils, "_compute_block_stats_kernel", stats_kernel)
    monkeypatch.setattr(utils, "_entropy_partials_kernel", entropy_kernel)
    monkeypatch.setattr(utils, "_probabilistic_rejection_kernel", verify_kernel)
    monkeypatch.setattr(utils, "resample", MagicMock())
    monkeypatch.setattr(utils, "_PERSISTENT_BUFFERS_DISABLED", False)
    utils._SCRATCH_BUFFERS.clear()

    inputs = _rejection_inputs()
    kwargs = dict(use_entropy_verify=True, posterior_threshold=0.9, posterior_alpha=0.4)
    utils.rejection_sample(**inputs, **kwargs)
    utils.rejection_sample(**inputs, **kwargs)
    first = entropy_kernel.calls[0][1]
    second = entropy_kernel.calls[1][1]
    assert first[5] is second[5]
    # Entropy partials are pooled under their own key, not aliased to target
    # block statistics (which the entropy kernel still reads).
    assert first[5] is not stats_kernel.calls[0][1][4]
    assert second[5] is not stats_kernel.calls[1][1][4]


def test_resample_pools_internal_scratch_buffers(monkeypatch):
    monkeypatch.setattr(
        resample_mod,
        "triton",
        SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b,
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        ),
    )
    resample_kernel = _FakeKernel(lambda *a, **k: None)
    finalize_kernel = _FakeKernel(lambda *a, **k: None)
    monkeypatch.setattr(resample_mod, "_resample_kernel", resample_kernel)
    monkeypatch.setattr(resample_mod, "_categorical_finalize_kernel", finalize_kernel)
    monkeypatch.setattr(resample_mod, "_get_vectorcore_num", lambda: 1)
    monkeypatch.setattr(resample_mod, "_PERSISTENT_BUFFERS_DISABLED", False)
    resample_mod._SCRATCH_BUFFERS.clear()

    num_reqs = 1
    sampled = torch.zeros(num_reqs, 2, dtype=torch.int64)
    num_sampled = torch.zeros(num_reqs, dtype=torch.int32)
    target_logits = torch.zeros(2, 32)
    target_lse = torch.zeros(num_reqs, dtype=torch.float32)
    draft_lse = torch.zeros(num_reqs, dtype=torch.float32)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    expanded_idx = torch.zeros(2, dtype=torch.int32)
    draft_sampled = torch.zeros(2, dtype=torch.int64)
    temperature = torch.ones(1)
    seed = torch.zeros(1, dtype=torch.int64)
    pos = torch.arange(2, dtype=torch.int32)

    def call():
        resample_mod.resample(
            sampled,
            num_sampled,
            target_logits,
            target_lse,
            None,
            draft_lse,
            cu,
            expanded_idx,
            draft_sampled,
            temperature,
            seed,
            pos,
            has_draft_logits=False,
        )

    call()
    call()
    first = resample_kernel.calls[0][1]
    second = resample_kernel.calls[1][1]
    for index in (0, 2, 4):
        assert first[index] is second[index]
    first_fin = finalize_kernel.calls[0][1]
    assert first_fin[3] is first[0]
    assert first_fin[5] is first[2]
    assert first_fin[7] is first[4]

    monkeypatch.setattr(resample_mod, "_PERSISTENT_BUFFERS_DISABLED", True)
    call()
    call()
    fresh_a = resample_kernel.calls[2][1]
    fresh_b = resample_kernel.calls[3][1]
    assert fresh_a[0] is not fresh_b[0]
    assert fresh_a[2] is not fresh_b[2]
    assert fresh_a[4] is not fresh_b[4]
    assert fresh_a[0] is not first[0]
