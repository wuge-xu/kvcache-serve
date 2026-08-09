import os


MODEL_NAME = os.getenv(
    "KVCACHE_MODEL",
    "sshleifer/tiny-gpt2",
)

DEFAULT_MAX_NEW_TOKENS = int(
    os.getenv(
        "MAX_NEW_TOKENS",
        "64",
    )
)

VLLM_BASE_URL = os.getenv(
    "VLLM_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

VLLM_MODEL = os.getenv(
    "VLLM_MODEL",
    "",
).strip()

VLLM_TIMEOUT_SECONDS = float(
    os.getenv(
        "VLLM_TIMEOUT_SECONDS",
        "60",
    )
)

VLLM_API_KEY = os.getenv(
    "VLLM_API_KEY",
    "",
).strip()