from typing import Any

from app.kvcache.cache_adapter import (
    kv_cache_adapter,
)
from app.kvcache.policy import (
    KVCachePolicy,
    KVCachePolicyContext,
    KVCachePolicyResult,
)


class SlidingWindowKVCachePolicy(
    KVCachePolicy
):
    name = "sliding_window"
    requires_absolute_position_ids = True

    def __init__(
        self,
        config: dict[str, Any] | None = None,
    ):
        super().__init__(config=config)

        raw_window_size = self.config.get(
            "window_size"
        )

        if (
            isinstance(raw_window_size, bool)
            or not isinstance(
                raw_window_size,
                int,
            )
            or raw_window_size <= 0
        ):
            raise ValueError(
                "sliding_window requires a "
                "positive integer window_size"
            )

        self.window_size = raw_window_size

    def apply(
        self,
        past_key_values: Any,
        context: KVCachePolicyContext,
    ) -> KVCachePolicyResult:
        actual_tokens_before = (
            kv_cache_adapter.get_seq_length(
                past_key_values
            )
        )

        cropped_cache = (
            kv_cache_adapter.keep_last_tokens(
                past_key_values,
                self.window_size,
            )
        )

        actual_tokens_after = (
            kv_cache_adapter.get_seq_length(
                cropped_cache
            )
        )

        return self.build_result(
            past_key_values=cropped_cache,
            context=context,
            tokens_after=actual_tokens_after,
            metadata={
                "cache_modified": (
                    actual_tokens_after
                    < actual_tokens_before
                ),
                "retention": "recent",
                "window_size": self.window_size,
                "actual_tokens_before": (
                    actual_tokens_before
                ),
                "actual_tokens_after": (
                    actual_tokens_after
                ),
            },
        )
