# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A6, reason="A6 sampling path")


@pytest.mark.parametrize("n", [1, 4, 33, 128])
def test_a6_draft_gather(n):
    from vllm_ascend.ops.triton.sample.a6_sampling import gather_draft_sampled

    slots = torch.arange(n - 1, -1, -1).repeat_interleave(6)
    local = torch.arange(6, dtype=torch.int32).repeat(n)
    indices = torch.randperm(n * 6, generator=torch.Generator().manual_seed(1214))
    tokens = torch.arange(n * 6, dtype=torch.int32) + 100
    positions = torch.empty(n * 6, dtype=torch.long)
    positions[indices] = 14 + local.long()
    prefill = 14 + torch.arange(n, dtype=torch.int32) % 2
    args = [tokens, positions, indices, slots, local, prefill]
    draft, pos = gather_draft_sampled(*(t.npu() for t in args))
    expected = tokens[indices].masked_fill((local > 0) & (prefill[slots] > 14), -1)
    torch.testing.assert_close(draft.cpu(), expected)
    torch.testing.assert_close(pos.cpu(), positions[indices])


def test_a6_post_update_mixed_rows():
    from vllm_ascend.ops.triton.sample.a6_sampling import post_update

    n = 35
    mapping = torch.arange(n - 1, -1, -1)
    mapping[2] = -1
    samples = torch.tensor([[1, 3, 1, 4, 5, 6]] * n)
    counts = torch.arange(n, dtype=torch.int32) % 7
    rejected = 6 - counts
    query = torch.arange(n + 1, dtype=torch.int32) * 6
    drafts = torch.arange(n * 5, dtype=torch.int32).reshape(n, 5)
    outputs = [
        torch.zeros(n, dtype=torch.int32),
        torch.zeros(n, 1, dtype=torch.long),
        torch.zeros(n, 8, dtype=torch.int32),
        torch.zeros(n, 12, dtype=torch.int32),
        torch.full((n,), 2, dtype=torch.int32),
        torch.full_like(drafts, -1),
    ]
    computed, last, bins, history, total, copied = [x.npu() for x in outputs]
    post_update(
        mapping.npu(),
        computed,
        last,
        bins,
        samples.npu(),
        counts.npu(),
        rejected.npu(),
        query.npu(),
        history,
        total,
        drafts.npu(),
        copied,
    )
    for row, slot in enumerate(mapping.tolist()):
        if slot < 0:
            continue
        k = counts[row].item()
        outputs[0][slot] = k
        if k:
            outputs[1][slot] = samples[row, k - 1]
        outputs[2][slot] = torch.bincount(samples[row, :k], minlength=8)
        outputs[3][slot, 2 : 2 + k] = samples[row, :k]
        outputs[4][slot] += k
        outputs[5][slot] = drafts[row]
    for actual, expected in zip((computed, last, bins, history, total, copied), outputs):
        torch.testing.assert_close(actual.cpu(), expected)
