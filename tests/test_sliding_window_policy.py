import torch

from app.inference.transformers_backend import (
    TransformersBackend,
)
from app.kvcache.cache_adapter import (
    kv_cache_adapter,
)
from app.kvcache.policy import (
    KVCachePolicyContext,
)
from app.kvcache.registry import (
    kv_cache_policy_registry,
)


class FakeDynamicLayer:
    def __init__(
        self,
        keys,
        values,
    ):
        self.keys = keys
        self.values = values


class FakeDynamicCache:
    def __init__(
        self,
        layers,
    ):
        self.layers = layers

    def get_seq_length(self):
        if not self.layers:
            return 0

        return int(
            self.layers[0].keys.shape[-2]
        )


def build_context(
    cached_tokens: int,
):
    return KVCachePolicyContext(
        request_id="sliding-window-test",
        stage="decode",
        decode_step=3,
        prompt_tokens=6,
        generated_tokens=3,
        cached_tokens=cached_tokens,
        model_name="test-model",
        device="cpu",
    )


def build_tensor(
    offset: int = 0,
):
    values = torch.arange(
        offset,
        offset + 6,
        dtype=torch.float32,
    )

    return values.reshape(
        1,
        1,
        6,
        1,
    )


def test_dynamic_cache_keeps_recent_tokens():
    keys = build_tensor()
    values = build_tensor(offset=100)

    original_keys = keys.clone()
    original_values = values.clone()

    cache = FakeDynamicCache(
        [
            FakeDynamicLayer(
                keys=keys,
                values=values,
            )
        ]
    )

    policy = kv_cache_policy_registry.create(
        "sliding-window",
        {
            "window_size": 4,
        },
    )

    result = policy.apply(
        cache,
        build_context(cached_tokens=6),
    )

    assert result.past_key_values is cache
    assert cache.get_seq_length() == 4

    assert torch.equal(
        cache.layers[0].keys,
        original_keys[..., -4:, :],
    )

    assert torch.equal(
        cache.layers[0].values,
        original_values[..., -4:, :],
    )

    assert result.tokens_before == 6
    assert result.tokens_after == 4
    assert result.evicted_tokens == 2
    assert result.metadata[
        "cache_modified"
    ] is True
    assert result.metadata[
        "window_size"
    ] == 4


def test_cache_under_budget_is_unchanged():
    cache = FakeDynamicCache(
        [
            FakeDynamicLayer(
                keys=build_tensor(),
                values=build_tensor(offset=100),
            )
        ]
    )

    policy = kv_cache_policy_registry.create(
        "sliding_window",
        {
            "window_size": 8,
        },
    )

    result = policy.apply(
        cache,
        build_context(cached_tokens=6),
    )

    assert cache.get_seq_length() == 6
    assert result.tokens_after == 6
    assert result.evicted_tokens == 0
    assert result.metadata[
        "cache_modified"
    ] is False


def test_legacy_cache_keeps_recent_tokens():
    keys = build_tensor()
    values = build_tensor(offset=100)

    legacy_cache = (
        (
            keys,
            values,
        ),
    )

    cropped = (
        kv_cache_adapter.keep_last_tokens(
            legacy_cache,
            3,
        )
    )

    assert isinstance(cropped, tuple)
    assert cropped[0][0].shape[-2] == 3

    assert torch.equal(
        cropped[0][0],
        keys[..., -3:, :],
    )

    assert torch.equal(
        cropped[0][1],
        values[..., -3:, :],
    )


def test_invalid_window_size_is_rejected():
    invalid_configs = [
        {},
        {
            "window_size": 0,
        },
        {
            "window_size": -1,
        },
        {
            "window_size": True,
        },
        {
            "window_size": "4",
        },
    ]

    for config in invalid_configs:
        try:
            kv_cache_policy_registry.create(
                "sliding_window",
                config,
            )
        except ValueError as error:
            assert (
                "positive integer window_size"
                in str(error)
            )
        else:
            raise AssertionError(
                "invalid window_size was accepted"
            )


def test_sliding_window_uses_absolute_positions():
    backend = TransformersBackend()

    policy = kv_cache_policy_registry.create(
        "sliding_window",
        {
            "window_size": 4,
        },
    )

    next_token = torch.tensor(
        [[42]],
        dtype=torch.long,
    )

    cache = object()

    decode_inputs = (
        backend.build_decode_inputs(
            policy=policy,
            next_token=next_token,
            past_key_values=cache,
            prompt_tokens=10,
            generated_tokens=1,
            device="cpu",
        )
    )

    assert decode_inputs["input_ids"] is next_token
    assert (
        decode_inputs["past_key_values"]
        is cache
    )
    assert decode_inputs["use_cache"] is True

    position_ids = decode_inputs[
        "position_ids"
    ]

    assert position_ids.dtype == torch.long
    assert tuple(position_ids.shape) == (1, 1)
    assert int(position_ids.item()) == 10

    later_inputs = (
        backend.build_decode_inputs(
            policy=policy,
            next_token=next_token,
            past_key_values=cache,
            prompt_tokens=10,
            generated_tokens=4,
            device="cpu",
        )
    )

    assert int(
        later_inputs["position_ids"].item()
    ) == 13


def test_full_policy_uses_default_positions():
    backend = TransformersBackend()

    policy = kv_cache_policy_registry.create(
        "full"
    )

    decode_inputs = (
        backend.build_decode_inputs(
            policy=policy,
            next_token=torch.tensor([[42]]),
            past_key_values=object(),
            prompt_tokens=10,
            generated_tokens=1,
            device="cpu",
        )
    )

    assert "position_ids" not in decode_inputs



def main():
    test_dynamic_cache_keeps_recent_tokens()
    test_cache_under_budget_is_unchanged()
    test_legacy_cache_keeps_recent_tokens()
    test_invalid_window_size_is_rejected()
    test_sliding_window_uses_absolute_positions()
    test_full_policy_uses_default_positions()

    print(
        "[PASS] Sliding Window Policy "
        "unit tests completed"
    )


if __name__ == "__main__":
    main()
