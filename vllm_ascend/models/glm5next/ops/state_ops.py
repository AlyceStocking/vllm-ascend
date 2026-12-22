# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend recurrent-state gather/scatter for the GLM-5.3-Flash KDA layers."""

import math

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.mamba.state_ops import (
    STATE_COPY_BLOCK_BYTES,
)
from vllm_ascend.ops.triton.mamba.state_ops import (
    gather_initial_states as gather_initial_states,
)


@triton.jit
def _scatter_state_rows(
    state,
    src,
    indices,
    state_stride,
    src_stride,
    index_stride,
    ROW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    target = tl.load(indices + row * index_stride).to(tl.int64)
    values = tl.load(src + row.to(tl.int64) * src_stride + offsets, offsets < ROW_SIZE, other=0)
    tl.store(state + target * state_stride + offsets, values, offsets < ROW_SIZE)


def scatter_states(state: torch.Tensor, src: torch.Tensor, indices: torch.Tensor) -> None:
    """Write unique selected state rows without a contiguous copy of the pool."""
    if state.device.type != "npu":
        state.index_copy_(0, indices.to(torch.int64), src)
        return
    if indices.numel() == 0 or math.prod(state.shape[1:]) == 0:
        return
    assert state.ndim >= 2 and src.ndim == state.ndim
    assert indices.ndim == 1 and indices.device == state.device
    assert src.shape == (indices.numel(), *state.shape[1:])
    assert indices.dtype in (torch.int32, torch.int64)
    assert state[0].is_contiguous() and src[0].is_contiguous()
    row_size = math.prod(state.shape[1:])
    block_size = min(triton.next_power_of_2(row_size), STATE_COPY_BLOCK_BYTES // state.element_size())
    _scatter_state_rows[(triton.cdiv(row_size, block_size), indices.numel())](
        state,
        src,
        indices,
        state.stride(0),
        src.stride(0),
        indices.stride(0),
        row_size,
        block_size,
    )
