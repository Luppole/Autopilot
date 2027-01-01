from collections.abc import Callable

import pytest
from conftest import FakeOpenRouter, FakeResponse, delta, sse

from free_router.chat import Chat, run_chat
from free_router.errors import InvalidRequestError, RouterError


def typed(*lines: str) -> Callable[[str], str]:
    left = list(lines)

    def read(prompt: str) -> str:
        if not left:
            raise EOFError
        return left.pop(0)

    return read


def answer(*parts: str) -> FakeResponse:
    return FakeResponse(
        200, stream=sse(*(delta(content=part) for part in parts), "[DONE]")
    )


def test_earlier_messages_are_sent_again(openrouter: FakeOpenRouter) -> None:
    openrouter.reply(answer("Hel", "lo"), answer("Fine"))
    chat = Chat(system="Be short")

    _, text = chat.ask("Hi")
    assert list(text) == ["Hel", "lo"]
    _, text = chat.ask("How are you?")
    assert "".join(text) == "Fine"

    assert openrouter.payloads[1]["messages"] == [
        {"role": "system", "content": "Be short"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]


def test_a_failed_question_is_forgotten(openrouter: FakeOpenRouter) -> None:
    openrouter.reply(FakeResponse(429, {}))
    chat = Chat()

    with pytest.raises(RouterError):
        chat.ask("Hi")

    assert chat.messages == []


def test_the_connection_closes_when_an_answer_is_stopped(
    openrouter: FakeOpenRouter,
) -> None:
    response = answer("one", "two")
    openrouter.reply(response)
    chat = Chat()

    _, text = chat.ask("Count")
    next(text)
    text.close()  # type: ignore[attr-defined]

    assert response.closed
    assert chat.messages[-1]["content"] == "one"


def test_one_model_can_be_picked(openrouter: FakeOpenRouter) -> None:
    chat = Chat("acme/beta:free")
    _, text = chat.ask("Hi")
    list(text)
    assert openrouter.calls == ["acme/beta:free"]

    with pytest.raises(InvalidRequestError):
        chat.pick("acme/paid")

    assert chat.model == "acme/beta:free"


def test_terminal(
    openrouter: FakeOpenRouter, capsys: pytest.CaptureFixture[str]
) -> None:
    openrouter.reply(FakeResponse(429, {}), answer("Hello ", "there"))
    chat = Chat()

    run_chat(
        chat,
        typed("", "Hi", "/model acme/paid", "/model acme/alpha:free", "/new", "/help"),
    )

    out = capsys.readouterr().out
    assert "(skipped 1)\nHello there\n" in out
    assert "error: 'acme/paid' is not a known free model" in out
    assert "/exit" in out
    assert chat.model == "acme/alpha:free"
    assert chat.messages == []


def test_exit(capsys: pytest.CaptureFixture[str]) -> None:
    run_chat(Chat(), typed("/exit", "never read"))
    assert "error" not in capsys.readouterr().out
