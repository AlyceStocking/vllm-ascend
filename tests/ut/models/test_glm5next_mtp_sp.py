# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.models.common.ops import sequence_parallel as sp

from vllm_ascend.models.glm5next import model as model_module
from vllm_ascend.models.glm5next import mtp as mtp_module

HIDDEN_SIZE = 4


class _Norm(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(HIDDEN_SIZE))
        self.variance_epsilon = 1e-6

    def forward(self, x, residual=None):
        if residual is not None:
            x = x + residual
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return normalized if residual is None else (normalized, x)


class _Attention(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.o_proj = SimpleNamespace(reduce_results=True)
        self.tp_size = kwargs["num_heads"]

    def forward(self, hidden_states, positions):
        assert hidden_states.shape[0] == positions.shape[0]
        self.hidden_states = hidden_states
        # Each TP rank contributes the same partial projection in this mock.
        self.output = hidden_states * (self.tp_size if self.o_proj.reduce_results else 1)
        return self.output


class _Experts(nn.Module):
    is_internal_router = True

    def forward(self, hidden_states, router_logits):
        self.hidden_states = hidden_states
        return hidden_states * 0.5


class _MoE(model_module.Glm5NextMoE):
    def __init__(self, parallel_config, **kwargs):
        nn.Module.__init__(self)
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        self.experts = _Experts()


@pytest.mark.parametrize("use_sp", [False, True])
@pytest.mark.parametrize("tp_size,num_tokens", [(2, 1), (2, 3), (2, 4), (8, 13), (8, 64), (8, 78), (8, 384)])
@pytest.mark.parametrize("last_rank", [False, True])
def test_mtp_sp_preserves_full_recycled_states(monkeypatch, use_sp, tp_size, num_tokens, last_rank):
    rank = tp_size - 1 if last_rank else 0
    monkeypatch.setattr(model_module, "Glm5NextMLAAttention", _Attention)
    monkeypatch.setattr(model_module, "Glm5NextMoE", _MoE)
    monkeypatch.setattr(model_module, "RMSNorm", _Norm)
    config = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=HIDDEN_SIZE,
        mhc=True,
        n_routed_experts=8,
        rms_norm_eps=1e-6,
        v_head_dim=HIDDEN_SIZE,
        kv_lora_rank=HIDDEN_SIZE,
        num_attention_heads=tp_size,
        qk_nope_head_dim=HIDDEN_SIZE,
        qk_rope_head_dim=HIDDEN_SIZE,
        q_lora_rank=HIDDEN_SIZE,
        max_position_embeddings=128,
        mla_use_nope=False,
        mlp_layer_types=["sparse"],
    )
    runtime = SimpleNamespace(
        cache_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=use_sp),
    )
    decoder = model_module.Glm5NextDecoderLayer(runtime, config, 1, is_mtp_layer=True)
    assert decoder.self_attn.o_proj.reduce_results is (not use_sp)

    predictor = mtp_module.Glm5NextMultiTokenPredictorLayer.__new__(mtp_module.Glm5NextMultiTokenPredictorLayer)
    nn.Module.__init__(predictor)
    predictor.enorm = _Norm()
    predictor.hnorm = _Norm()
    predictor.eh_proj = nn.Linear(2 * HIDDEN_SIZE, HIDDEN_SIZE, bias=False)
    eye = torch.eye(HIDDEN_SIZE)
    with torch.no_grad():
        predictor.eh_proj.weight.copy_(torch.cat([eye, 0.5 * eye], dim=1))
    projected_rows = []
    predictor.eh_proj.register_forward_pre_hook(lambda _, args: projected_rows.append(args[0].shape[0]))
    predictor.mtp_block = decoder
    predictor.shared_head = nn.Module()
    predictor.shared_head.norm = _Norm()
    # Isolate the unrelated fused input normalization kernel.
    monkeypatch.setattr(mtp_module, "fused_eh_norm", lambda p, e, h, *args: torch.cat([e, h], dim=-1))

    collectives: list[str] = []

    def pad(x):
        return torch.nn.functional.pad(x, (0, 0, 0, (-x.shape[0]) % tp_size))

    def shard(x):
        return x.chunk(tp_size, dim=0)[rank]

    def reduce_scatter(x, dim):
        assert dim == 0
        assert collectives[-1] == "ag_attention"
        collectives.append("rs")
        torch.testing.assert_close(x, pad(decoder.self_attn.output))
        if num_tokens % tp_size == 0:
            assert x is decoder.self_attn.output
        return shard(x * tp_size)

    def all_gather(x, dim):
        assert dim == 0
        if x.shape[-1] == HIDDEN_SIZE:
            collectives.append("ag_attention")
            full_states = norm(combined)
        else:
            assert collectives[-1] == "rs"
            collectives.append("ag_output")
            full_states = torch.cat([normalized * 0.5, residual], dim=-1)
        torch.testing.assert_close(x, shard(pad(full_states)))
        return pad(full_states)

    # Exercise the real SP row padding and slicing; mock only communication.
    monkeypatch.setattr(sp, "get_tp_group", lambda: SimpleNamespace(device_communicator=None))
    monkeypatch.setattr(sp, "tensor_model_parallel_all_gather", all_gather)
    monkeypatch.setattr(sp, "tensor_model_parallel_reduce_scatter", reduce_scatter)
    monkeypatch.setattr(sp, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(sp, "get_tensor_model_parallel_rank", lambda: rank)
    # A second chunk/gather inside MoE would corrupt the rank-local token layout.
    monkeypatch.setattr(model_module, "sequence_parallel_chunk", lambda x: pytest.fail("double sharding"))
    monkeypatch.setattr(model_module, "tensor_model_parallel_all_gather", lambda *args: pytest.fail("early gather"))

    embeds = torch.arange(num_tokens * HIDDEN_SIZE, dtype=torch.float32).view(num_tokens, HIDDEN_SIZE) / 10
    hidden = torch.flip(embeds, dims=[-1])
    original_embeds = embeds.clone()
    norm = _Norm()
    for step in range(5):
        combined = embeds + 0.5 * hidden
        normalized, residual = norm(norm(combined) * tp_size, combined)
        expected, _ = norm(normalized * 0.5, residual)
        logits_hidden, recycled_hidden = predictor(
            torch.arange(num_tokens), torch.arange(num_tokens) + step, hidden, embeds, step
        )
        for output in (logits_hidden, recycled_hidden):
            assert output.shape == (num_tokens, HIDDEN_SIZE)
            torch.testing.assert_close(output, expected)
        torch.testing.assert_close(decoder.mlp.experts.hidden_states, shard(pad(normalized)) if use_sp else normalized)
        torch.testing.assert_close(decoder.self_attn.hidden_states, norm(combined))
        hidden = recycled_hidden
    rows_per_rank = (num_tokens + tp_size - 1) // tp_size if use_sp else num_tokens
    assert projected_rows == [rows_per_rank] * 5
    expected_collectives = ["ag_attention", "rs", "ag_output"] * 5 if use_sp else []
    assert collectives == expected_collectives
    torch.testing.assert_close(embeds, original_embeds)
