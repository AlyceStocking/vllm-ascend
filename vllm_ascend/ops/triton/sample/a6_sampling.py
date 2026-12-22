# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A6 MRv2 sampling kernels with scalar indirect memory operations."""

import torch
from vllm.triton_utils import tl, triton

# Larger grids missed writes in the 968B7 sampling path. Sweep all rows even
# when the number of requests or logits is greater than the launch budget.
_MAX_PROGRAMS = 32


@triton.jit
def _gather_draft_rows(out, pos_out, tokens, positions, indices, requests, local, prefill, n):
    # On 968B7 the vector indirect loads in the upstream gather can return
    # uninitialized data after the first lane. Keep each lookup scalar.
    for row in range(tl.program_id(0), n, tl.num_programs(0)):
        token_idx = tl.load(indices + row)
        req = tl.load(requests + row)
        step = tl.load(local + row)
        token = tl.load(tokens + token_idx)
        pos = tl.load(positions + token_idx)
        placeholder = (step > 0) & (pos - step < tl.load(prefill + req))
        tl.store(out + row, tl.where(placeholder, -1, token))
        tl.store(pos_out + row, pos)


def gather_draft_sampled(input_ids, positions, logits_indices, expanded_idx_mapping, expanded_local_pos, prefill_len):
    n = logits_indices.numel()
    draft = input_ids.new_empty(n)
    pos = positions.new_empty(n)
    if n:
        _gather_draft_rows[(min(n, _MAX_PROGRAMS),)](
            draft,
            pos,
            input_ids,
            positions,
            logits_indices,
            expanded_idx_mapping,
            expanded_local_pos,
            prefill_len,
            n,
            num_warps=1,
        )
    return draft, pos


@triton.jit
def _update_rows(
    mapping,
    computed,
    last,
    bins,
    samples,
    counts,
    rejected,
    cu_query,
    history,
    total,
    drafts,
    drafts_out,
    n,
    sample_stride,
    col_stride,
    history_stride,
    bin_stride,
    draft_width: tl.constexpr,
):
    for row in range(tl.program_id(0), n, tl.num_programs(0)):
        slot = tl.load(mapping + row)
        if slot >= 0:
            count = tl.load(counts + row)
            start = tl.load(total + slot)
            for col in range(count):
                token = tl.load(samples + row * sample_stride + col * col_stride)
                tl.store(history + slot * history_stride + start + col, token)
                if bins is not None:
                    # A request exclusively owns its slot. Count repeated tokens in order.
                    ptr = bins + slot * bin_stride + token
                    tl.store(ptr, tl.load(ptr) + 1)
            if count > 0:
                token = tl.load(samples + row * sample_stride + (count - 1) * col_stride)
                tl.store(last + slot, token)
                tl.store(total + slot, start + count)
            delta = -tl.load(rejected + row)
            if cu_query is not None:
                delta += tl.load(cu_query + row + 1) - tl.load(cu_query + row)
            tl.store(computed + slot, tl.load(computed + slot) + delta)
            if drafts is not None:
                for col in range(draft_width):
                    tl.store(drafts_out + slot * draft_width + col, tl.load(drafts + row * draft_width + col))


def post_update(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    output_bin_counts: torch.Tensor | None,
    sampled_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_tokens_out: torch.Tensor | None = None,
) -> None:
    n = idx_mapping.numel()
    if not n:
        return
    if draft_tokens is not None:
        assert draft_tokens_out is not None and draft_tokens.size(1) == draft_tokens_out.size(1)
        assert draft_tokens.is_contiguous() and draft_tokens_out.is_contiguous()
    if sampled_tokens.ndim == 1:
        sampled_tokens = sampled_tokens.unsqueeze(1)
    _update_rows[(min(n, _MAX_PROGRAMS),)](
        idx_mapping,
        num_computed_tokens,
        last_sampled_tokens,
        output_bin_counts,
        sampled_tokens,
        num_sampled,
        num_rejected,
        query_start_loc,
        all_token_ids,
        total_len,
        draft_tokens,
        draft_tokens_out,
        n,
        sampled_tokens.stride(0),
        sampled_tokens.stride(1),
        all_token_ids.stride(0),
        output_bin_counts.stride(0) if output_bin_counts is not None else 0,
        draft_tokens.size(1) if draft_tokens is not None else 0,
        num_warps=1,
    )
