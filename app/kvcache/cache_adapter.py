from typing import Any


class KVCacheAdapter:
    def is_tensor_like(
        self,
        value: Any,
    ) -> bool:
        return (
            hasattr(value, "shape")
            and len(value.shape) >= 2
        )

    def slice_last_tokens(
        self,
        tensor: Any,
        max_tokens: int,
    ):
        if not self.is_tensor_like(tensor):
            raise TypeError(
                "KV Cache entry is not tensor-like"
            )

        return tensor[
            ...,
            -max_tokens:,
            :,
        ]

    def get_seq_length(
        self,
        past_key_values: Any,
    ) -> int:
        if past_key_values is None:
            return 0

        get_seq_length = getattr(
            past_key_values,
            "get_seq_length",
            None,
        )

        if callable(get_seq_length):
            return max(
                0,
                int(get_seq_length()),
            )

        layers = getattr(
            past_key_values,
            "layers",
            None,
        )

        if layers:
            keys = getattr(
                layers[0],
                "keys",
                None,
            )

            if self.is_tensor_like(keys):
                return int(keys.shape[-2])

        if isinstance(
            past_key_values,
            (tuple, list),
        ):
            if not past_key_values:
                return 0

            first_layer = past_key_values[0]

            if (
                isinstance(
                    first_layer,
                    (tuple, list),
                )
                and first_layer
                and self.is_tensor_like(
                    first_layer[0]
                )
            ):
                return int(
                    first_layer[0].shape[-2]
                )

        raise TypeError(
            "unsupported KV Cache structure: "
            f"{type(past_key_values).__module__}."
            f"{type(past_key_values).__name__}"
        )

    def keep_last_tokens(
        self,
        past_key_values: Any,
        max_tokens: int,
    ):
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise ValueError(
                "max_tokens must be a positive integer"
            )

        if past_key_values is None:
            return None

        current_length = self.get_seq_length(
            past_key_values
        )

        if current_length <= max_tokens:
            return past_key_values

        layers = getattr(
            past_key_values,
            "layers",
            None,
        )

        if layers is not None:
            for layer in layers:
                keys = getattr(
                    layer,
                    "keys",
                    None,
                )
                values = getattr(
                    layer,
                    "values",
                    None,
                )

                layer.keys = self.slice_last_tokens(
                    keys,
                    max_tokens,
                )
                layer.values = self.slice_last_tokens(
                    values,
                    max_tokens,
                )

            return past_key_values

        if isinstance(
            past_key_values,
            (tuple, list),
        ):
            cropped_layers = []

            for layer in past_key_values:
                if (
                    not isinstance(
                        layer,
                        (tuple, list),
                    )
                    or len(layer) < 2
                ):
                    raise TypeError(
                        "invalid legacy KV Cache layer"
                    )

                entries = list(layer)
                entries[0] = self.slice_last_tokens(
                    entries[0],
                    max_tokens,
                )
                entries[1] = self.slice_last_tokens(
                    entries[1],
                    max_tokens,
                )

                if isinstance(layer, tuple):
                    cropped_layers.append(
                        tuple(entries)
                    )
                else:
                    cropped_layers.append(entries)

            if isinstance(
                past_key_values,
                tuple,
            ):
                return tuple(cropped_layers)

            return cropped_layers

        raise TypeError(
            "unsupported KV Cache structure: "
            f"{type(past_key_values).__module__}."
            f"{type(past_key_values).__name__}"
        )


kv_cache_adapter = KVCacheAdapter()
