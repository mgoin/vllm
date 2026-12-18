# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ML5 ROCm indexer K-cache layout: real writer/reader regression."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and torch.cuda.is_available()),
    reason="ML5 ROCm indexer cache layout test needs a ROCm GPU",
)


def _ml5_indexer_cache_layout(monkeypatch: pytest.MonkeyPatch) -> str | None:
    """Return cache_layout that MistralLarge5Indexer passes to SparseAttnIndexer."""
    from vllm.models.mistral.mistral_large5.nvidia import indexer as indexer_mod

    captured: dict[str, object] = {}

    class _FakeSparseAttnIndexer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured["cache_layout"] = kwargs.get("cache_layout")

    class _FakeCache(torch.nn.Module):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__()

    monkeypatch.setattr(indexer_mod, "SparseAttnIndexer", _FakeSparseAttnIndexer)
    monkeypatch.setattr(indexer_mod, "MistralIndexerCache", _FakeCache)
    monkeypatch.setattr(indexer_mod, "LayerNorm", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(
        indexer_mod, "ReplicatedLinear", lambda *a, **k: torch.nn.Identity()
    )
    monkeypatch.setattr(
        indexer_mod,
        "MergedColumnParallelLinear",
        lambda *a, **k: torch.nn.Identity(),
    )
    monkeypatch.setattr(indexer_mod, "_max_prefill_buffer_size", lambda *a, **k: 1024)
    monkeypatch.setattr(
        indexer_mod, "indexer_cache_row", lambda _config: (132, torch.uint8)
    )
    config = SimpleNamespace(
        hidden_size=3072,
        index_n_heads=4,
        index_head_dim=128,
        index_topk=2048,
        dsa_fp8_indexer=True,
        indexer_norm_eps=1e-6,
        dsa_fp8_indexer_q_amax_floor=0.0,
        dsa_fp8_indexer_k_amax_floor=0.0,
    )
    vllm_config = SimpleNamespace(
        quant_config=None,
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
    )
    indexer_mod.MistralLarge5Indexer(
        vllm_config=vllm_config,
        config=config,
        topk_indices_buffer=torch.empty(1, 2048, dtype=torch.int32),
        prefix="model.layers.0.self_attn.indexer",
    )
    return captured.get("cache_layout")  # type: ignore[return-value]


def _write_and_read(
    layout: str | None,
    *,
    read_with_triton: bool,
) -> tuple[int, torch.Tensor]:
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        indexer_k_quant_and_cache_triton,
        rocm_fp8_paged_mqa_logits,
        rocm_fp8_paged_mqa_logits_triton,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    device = torch.device("cuda")
    init_workspace_manager(device)
    torch.manual_seed(0)

    head_size = 128
    num_heads = 4
    block_size = 128
    top_k = 2048
    needle = top_k + 17
    seq_len = needle + 32
    max_model_len = 2560
    num_pages = (seq_len + block_size - 1) // block_size

    fp8_dtype = current_platform.fp8_dtype()
    q = torch.randn(1, 1, num_heads, head_size, device=device, dtype=torch.bfloat16).to(
        fp8_dtype
    )
    weights = torch.ones(1, num_heads, device=device, dtype=torch.float32)
    k_bf16 = torch.zeros(
        num_pages * block_size, head_size, device=device, dtype=torch.bfloat16
    )
    # One key past the top-k window is the only key that scores positively.
    k_bf16[needle] = (q.float()[0, 0, 0] * 4.0).to(torch.bfloat16)
    slot = torch.arange(num_pages * block_size, device=device, dtype=torch.int32)
    cache = torch.zeros(
        num_pages, block_size, head_size + 4, device=device, dtype=torch.uint8
    )
    indexer_k_quant_and_cache_triton(
        k_bf16, cache, slot, 128, "ue8m0", cache_layout=layout
    )
    kv_cache = cache.unsqueeze(2)
    context_lens = torch.tensor([seq_len], device=device, dtype=torch.int32)
    block_tables = torch.arange(num_pages, device=device, dtype=torch.int32).view(1, -1)
    if read_with_triton:
        row = rocm_fp8_paged_mqa_logits_triton(
            q, kv_cache, weights, context_lens, block_tables, max_model_len
        )[0, :seq_len]
    else:
        row = rocm_fp8_paged_mqa_logits(
            q,
            kv_cache,
            weights,
            context_lens,
            block_tables,
            torch.zeros(8, 2, device=device, dtype=torch.int32),
            max_model_len,
            compress_ratio=1,
            cache_layout=layout,
        )[0, :seq_len]
    return needle, row


@torch.inference_mode()
def test_ml5_rocm_indexer_layout_writer_reader_past_topk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = _ml5_indexer_cache_layout(monkeypatch)
    needle, row = _write_and_read(layout, read_with_triton=True)
    top_k = 2048
    top = torch.topk(row, k=top_k).indices
    assert int(needle) in top.tolist(), "key past top-k window was not recovered"
    assert row[needle] > row[0]


@torch.inference_mode()
def test_rocm_indexer_default_shuffle_layout_unchanged() -> None:
    needle, row = _write_and_read(None, read_with_triton=False)
    assert row[needle] > row[0]
