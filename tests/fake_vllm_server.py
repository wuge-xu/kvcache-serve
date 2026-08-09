from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


app = FastAPI(
    title="KVCache-Serve Fake vLLM Server",
    version="1.0.0",
)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int = Field(
        default=16,
        gt=0,
    )
    temperature: float = 0.0
    stream: bool = False


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "fake-vllm",
    }


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": "fake-qwen",
                "object": "model",
                "owned_by": "fake-vllm",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
) -> dict[str, Any]:
    if request.stream:
        raise HTTPException(
            status_code=400,
            detail=(
                "fake vLLM server only "
                "supports non-streaming requests"
            ),
        )

    user_messages = [
        message.content
        for message in request.messages
        if message.role == "user"
    ]

    if not user_messages:
        raise HTTPException(
            status_code=400,
            detail="user message is required",
        )

    prompt = user_messages[-1]

    answer = (
        "Fake vLLM response: "
        f"{prompt}"
    )

    prompt_tokens = max(
        1,
        len(prompt.split()),
    )

    completion_tokens = max(
        1,
        len(answer.split()),
    )

    return {
        "id": "chatcmpl-fake-vllm",
        "object": "chat.completion",
        "created": 1786170000,
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": answer,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": (
                prompt_tokens
            ),
            "completion_tokens": (
                completion_tokens
            ),
            "total_tokens": (
                prompt_tokens
                + completion_tokens
            ),
        },
    }