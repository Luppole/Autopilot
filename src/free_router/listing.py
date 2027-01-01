"""Show and filter the saved list of free models."""

from typing import Any

from free_router.capabilities import unfit_reason
from free_router.storage import Record, load_free_models


def find_models(
    words: str = "", tools: bool = False, images: bool = False, context: int = 0
) -> list[Record]:
    """Free models that match every word and can do what's asked, the
    largest context first."""

    # The same checks that routing uses for a request that needs these.
    payload: dict[str, Any] = {"messages": []}

    if tools:
        payload["tools"] = [{}]

    if images:
        payload["messages"] = [{"content": [{"type": "image_url"}]}]

    found = [
        model
        for model in load_free_models()
        if all(word in _searched(model) for word in words.lower().split())
        and unfit_reason(model, payload, 0) is None
        and _context(model) >= context
    ]

    return sorted(found, key=lambda model: (-_context(model), model["id"]))


def _searched(model: Record) -> str:
    return f"{model['id']} {model.get('name', '')}".lower()


def _context(model: Record) -> int:
    length = model.get("context_length")
    return length if isinstance(length, int) else 0


def _abilities(model: Record) -> str:
    architecture = model.get("architecture")
    modalities = (
        architecture.get("input_modalities") if isinstance(architecture, dict) else None
    )
    abilities = [
        name
        for name, listed in (
            ("tools", model.get("supported_parameters")),
            ("image", modalities),
        )
        if isinstance(listed, list) and name in listed
    ]
    return ", ".join(abilities).replace("image", "images")


def format_models(models: list[Record]) -> str:
    rows = [("Model", "Context", "Can use")] + [
        (
            str(model["id"]),
            f"{_context(model):,}" if _context(model) else "?",
            _abilities(model),
        )
        for model in models
    ]
    first, second = (max(len(row[i]) for row in rows) for i in (0, 1))

    return "\n".join(
        f"{name:<{first}}  {context:>{second}}  {abilities}".rstrip()
        for name, context, abilities in rows
    )
