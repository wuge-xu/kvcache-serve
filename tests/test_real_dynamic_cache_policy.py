from types import SimpleNamespace

import torch
from transformers import GPT2Config
from transformers.cache_utils import DynamicCache

from app.inference.transformers_backend import (
    TransformersBackend,
)
from app.kvcache.registry import (
    kv_cache_policy_registry,
)


def build_model_config():
    return GPT2Config(
        n_layer=1,
        n_head=1,
        n_embd=4,
    )


def build_request():
    return SimpleNamespace(
        request_id="real-dynamic-cache-test",
    )


def build_states(
    start: int,
    length: int,
):
    keys = torch.arange(
        start,
        start + length,
        dtype=torch.float32,
    ).reshape(
        1,
        1,
        length,
        1,
    )

    values = torch.arange(
        start + 100,
        start + 100 + length,
        dtype=torch.float32,
    ).reshape(
        1,
        1,
        length,
        1,
    )

    return keys, values


def build_dynamic_cache(
    start: int = 0,
    length: int = 6,
):
    cache = DynamicCache()

    keys, values = build_states(
        start=start,
        length=length,
    )

    cache.update(
        keys,
        values,
        layer_idx=0,
    )

    return cache


def test_full_policy_preserves_real_dynamic_cache():
    backend = TransformersBackend()

    policy = kv_cache_policy_registry.create(
        "full",
    )

    cache = build_dynamic_cache()

    original_keys = (
        cache.layers[0]
        .keys
        .clone()
    )

    result = backend.apply_policy(
        policy=policy,
        past_key_values=cache,
        request=build_request(),
        stage="prefill",
        decode_step=0,
        generated_tokens=0,
        model_name="dynamic-cache-test",
        device="cpu",
        model_config=build_model_config(),
        model_dtype="torch.float32",
        prompt_tokens=6,
    )

    assert result.past_key_values is cache

    assert result.tokens_before == 6
    assert result.tokens_after == 6
    assert result.evicted_tokens == 0

    assert cache.get_seq_length() == 6

    assert torch.equal(
        cache.layers[0].keys,
        original_keys,
    )


def test_sliding_window_tracks_real_dynamic_cache_eviction():
    backend = TransformersBackend()

    policy = kv_cache_policy_registry.create(
        "sliding_window",
        {
            "window_size": 4,
        },
    )

    cache = build_dynamic_cache()

    first = backend.apply_policy(
        policy=policy,
        past_key_values=cache,
        request=build_request(),
        stage="prefill",
        decode_step=0,
        generated_tokens=0,
        model_name="dynamic-cache-test",
        device="cpu",
        model_config=build_model_config(),
        model_dtype="torch.float32",
        prompt_tokens=6,
    )

    assert first.past_key_values is cache

    assert first.tokens_before == 6
    assert first.tokens_after == 4
    assert first.evicted_tokens == 2

    assert cache.get_seq_length() == 4

    assert (
        cache.layers[0]
        .keys
        .flatten()
        .tolist()
        == [
            2.0,
            3.0,
            4.0,
            5.0,
        ]
    )

    next_keys, next_values = build_states(
        start=6,
        length=1,
    )

    cache.update(
        next_keys,
        next_values,
        layer_idx=0,
    )

    assert cache.get_seq_length() == 5

    second = backend.apply_policy(
        policy=policy,
        past_key_values=cache,
        request=build_request(),
        stage="decode",
        decode_step=1,
        generated_tokens=1,
        model_name="dynamic-cache-test",
        device="cpu",
        model_config=build_model_config(),
        model_dtype="torch.float32",
        prompt_tokens=6,
    )

    assert second.past_key_values is cache

    assert second.tokens_before == 5
    assert second.tokens_after == 4
    assert second.evicted_tokens == 1

    assert cache.get_seq_length() == 4

    assert (
        cache.layers[0]
        .keys
        .flatten()
        .tolist()
        == [
            3.0,
            4.0,
            5.0,
            6.0,
        ]
    )
