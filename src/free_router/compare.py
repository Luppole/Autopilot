"""Ask several free models the same question at the same time."""

import queue
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from free_router.capabilities import estimate_prompt_tokens
from free_router.errors import InvalidRequestError, RouterError
from free_router.routing import AllModelsFailed, Payload, candidate_models, route

MIN_MODELS = 2
MAX_MODELS = 6


@dataclass(frozen=True)
class Reply:
    """One model's answer, or why there is none."""

    model: str | None
    text: str = ""
    error: str | None = None
    seconds: float = 0
    tokens: int | None = None


def compare(
    prompt: str, models: list[str] | None = None, count: int = 3
) -> Iterator[Reply]:
    """Replies in the order they arrive, so the fastest model is first.

    With `models`, each of them is asked once. Without, `count` free
    models answer: when one fails, the next in line takes its place.
    Bad requests are raised here, before any model is called.
    """

    if not prompt.strip():
        raise InvalidRequestError("`prompt` must not be empty.")

    payload: Payload = {"messages": [{"role": "user", "content": prompt}]}
    tokens = estimate_prompt_tokens(payload)

    if models:
        models = list(dict.fromkeys(models))
        count = len(models)

        if "auto" in models:
            raise InvalidRequestError('Name the models to compare, not "auto".')

    if not MIN_MODELS <= count <= MAX_MODELS:
        raise InvalidRequestError(
            f"Compare between {MIN_MODELS} and {MAX_MODELS} models, not {count}."
        )

    if models:
        for model in models:
            candidate_models({**payload, "model": model}, tokens)
        lines = [_line([model]) for model in models]
    else:
        ids = [model["id"] for model in candidate_models(payload, tokens)]
        shared = _line(ids)
        lines = [shared] * min(count, len(ids))

    return _replies(payload, lines)


def _line(ids: list[str]) -> "queue.SimpleQueue[str]":
    line: queue.SimpleQueue[str] = queue.SimpleQueue()

    for model_id in ids:
        line.put(model_id)

    return line


def _replies(
    payload: Payload, lines: list["queue.SimpleQueue[str]"]
) -> Iterator[Reply]:
    with ThreadPoolExecutor(len(lines)) as pool:
        jobs = [pool.submit(_first_answer, payload, line) for line in lines]

        for job in as_completed(jobs):
            yield job.result()


def _first_answer(payload: Payload, line: "queue.SimpleQueue[str]") -> Reply:
    """Ask the models waiting in `line` until one answers."""

    reply = Reply(None, error="No more free models to try.")

    while True:
        try:
            model = line.get_nowait()
        except queue.Empty:
            return reply

        reply = _ask(payload, model)

        if reply.error is None:
            return reply


def _ask(payload: Payload, model: str) -> Reply:
    started = time.monotonic()

    try:
        data = route({**payload, "model": model}).data or {}
    except RouterError as error:
        # Only one model was asked, so its own error says more than the summary.
        attempts = error.attempts if isinstance(error, AllModelsFailed) else []
        reason = attempts[-1].error if attempts else error.message
        return Reply(model, error=reason, seconds=round(time.monotonic() - started, 2))

    message = data["choices"][0].get("message")
    text = message.get("content") if isinstance(message, dict) else None
    usage = data.get("usage")
    tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None

    return Reply(
        model,
        text=text if isinstance(text, str) else "",
        seconds=round(time.monotonic() - started, 2),
        tokens=tokens if isinstance(tokens, int) else None,
    )
