import json
from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Body
from fastapi.responses import StreamingResponse

from free_router.compare import compare

router = APIRouter()


@router.post("/api/compare", response_model=None)
def compare_models(
    prompt: Annotated[str, Body()],
    models: Annotated[list[str] | None, Body()] = None,
    count: Annotated[int, Body()] = 3,
) -> StreamingResponse:
    """One JSON object per line, sent as soon as that model is done."""

    replies = compare(prompt, models, count)

    def lines() -> Iterator[str]:
        for reply in replies:
            yield json.dumps(asdict(reply), ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")
