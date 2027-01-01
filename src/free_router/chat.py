"""A conversation in the terminal, answered by free models."""

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

from free_router.errors import InvalidRequestError, RouterError
from free_router.routing import RouteResult, route
from free_router.sse import SSEParser, parse_chunk
from free_router.storage import load_free_models

HELP = """\
/model       show who answers
/model ID    always ask one model ("auto" goes back to any free model)
/new         start a new conversation
/exit        leave (Ctrl+D works too)"""


class Chat:
    def __init__(self, model: str = "auto", system: str | None = None) -> None:
        self.model = "auto"
        self.system = system
        self.messages: list[dict[str, Any]] = []
        self.pick(model)
        self.reset()

    def reset(self) -> None:
        self.messages = (
            [{"role": "system", "content": self.system}] if self.system else []
        )

    def pick(self, model: str) -> None:
        if model != "auto" and model not in {m["id"] for m in load_free_models()}:
            raise InvalidRequestError(
                f"{model!r} is not a known free model. "
                "Run `free-router models` to see them."
            )
        self.model = model

    def ask(self, text: str) -> tuple[RouteResult, Iterator[str]]:
        """Who answers, and the answer as it's written.

        The question and the answer only join the conversation once
        there is an answer, so a failed question can be asked again.
        """

        question = {"role": "user", "content": text}
        result = route(
            {"model": self.model, "messages": [*self.messages, question]}, stream=True
        )
        return result, self._read(question, result)

    def _read(self, question: dict[str, Any], result: RouteResult) -> Iterator[str]:
        assert result.chunks is not None
        assert result.response is not None
        answer = ""

        try:
            with contextlib.closing(result.response):
                for text in read_text(result.chunks):
                    answer += text
                    yield text
        finally:
            if answer:
                self.messages += [question, {"role": "assistant", "content": answer}]


def read_text(chunks: Iterator[bytes]) -> Iterator[str]:
    """The written text in an OpenAI-style stream."""

    parser = SSEParser()

    for chunk in chunks:
        for data in parser.feed(chunk):
            yield from _text(data)

    for data in parser.finish():
        yield from _text(data)


def _text(data: str) -> Iterator[str]:
    chunk = parse_chunk(data)
    choices = chunk.get("choices") if chunk else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    delta = choice.get("delta") if isinstance(choice, dict) else None
    text = delta.get("content") if isinstance(delta, dict) else None

    if isinstance(text, str) and text:
        yield text


def run_chat(chat: Chat, read: Callable[[str], str] = input) -> None:
    print("Type a message, or /help.")

    while True:
        try:
            line = read("\n> ").strip()
        except EOFError:
            print()
            return

        if line == "/exit":
            return

        if not line:
            continue

        try:
            if line.startswith("/"):
                _command(chat, line)
            else:
                _answer(chat, line)
        except RouterError as error:
            print(f"error: {error.message}")


def _command(chat: Chat, line: str) -> None:
    name, _, value = line.partition(" ")

    if name == "/new":
        chat.reset()
        print("New conversation.")
    elif name == "/model":
        if value.strip():
            chat.pick(value.strip())
        print("Any free model answers." if chat.model == "auto" else chat.model)
    else:
        print(HELP)


def _answer(chat: Chat, line: str) -> None:
    result, text = chat.ask(line)
    skipped = f" (skipped {len(result.attempts)})" if result.attempts else ""
    print(f"{result.model}{skipped}")

    try:
        for part in text:
            print(part, end="", flush=True)
    except KeyboardInterrupt:
        # Stops this answer, not the whole chat.
        print(" [stopped]", end="")
    except OSError as error:
        # requests' errors are OSErrors too.
        print(f"\nThe answer broke off: {error}", end="")

    print()
