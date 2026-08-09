from fastapi import (
    APIRouter,
    HTTPException,
)

from app.inference.backend_health import (
    backend_health_service,
)
from app.inference.model_loader import (
    model_loader,
)
from app.kvcache.runtime import (
    kv_cache_runtime,
)


router = APIRouter(
    prefix="/runtime",
    tags=["runtime"],
)


@router.get("/status")
async def runtime_status():
    model_info = {
        "configured_model": (
            model_loader.model_name
        ),
        "loaded": model_loader._loaded,
        "device": model_loader.device,
    }

    return {
        "service": "kvcache-serve",
        "model": model_info,
        "inference_backends": (
            backend_health_service
            .snapshot()
        ),
        **kv_cache_runtime.get_status(),
    }


@router.get("/backends")
async def backend_status():
    return (
        backend_health_service.snapshot()
    )


@router.get(
    "/backends/{selector}"
)
async def single_backend_status(
    selector: str,
):
    try:
        health = (
            backend_health_service
            .get_backend_health(
                selector
            )
        )

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error),
        ) from error

    return health.to_dict()