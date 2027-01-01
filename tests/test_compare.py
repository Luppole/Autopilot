import json
import threading

import pytest
from conftest import FakeOpenRouter, FakeResponse, completion
from fastapi.testclient import TestClient

from free_router import routing
from free_router.cli import main
from free_router.compare import compare
from free_router.errors import InvalidRequestError

ALPHA, BETA, GAMMA = (f"acme/{name}:free" for name in ("alpha", "beta", "gamma"))


def answer_by_model(monkeypatch: pytest.MonkeyPatch, failing: set[str]) -> None:
    """Every model says its own name, except the failing ones."""

    def post_chat(payload: dict[str, str], timeout: float) -> FakeResponse:
        model = payload["model"]
        if model in failing:
            return FakeResponse(503, {"error": "down"})
        return FakeResponse(200, completion(f"I am {model}"))

    monkeypatch.setattr(routing, "post_chat", post_chat)


def test_named_models_each_answer_once(openrouter: FakeOpenRouter) -> None:
    replies = list(compare("Hi", [ALPHA, BETA, ALPHA]))

    assert sorted(openrouter.calls) == [ALPHA, BETA]
    assert {reply.model for reply in replies} == {ALPHA, BETA}
    assert all(reply.text == "hi" and reply.tokens == 5 for reply in replies)


def test_a_named_model_that_fails_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer_by_model(monkeypatch, {BETA})

    replies = {reply.model: reply for reply in compare("Hi", [ALPHA, BETA])}

    assert replies[ALPHA].text == f"I am {ALPHA}"
    assert replies[BETA].error == '{"error": "down"}'


def test_another_model_takes_the_place_of_one_that_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer_by_model(monkeypatch, {BETA})

    replies = list(compare("Hi", count=2))

    assert {reply.model for reply in replies} == {ALPHA, GAMMA}
    assert all(reply.error is None for reply in replies)


def test_models_are_asked_at_the_same_time(monkeypatch: pytest.MonkeyPatch) -> None:
    everyone = threading.Barrier(3, timeout=5)

    def post_chat(payload: dict[str, str], timeout: float) -> FakeResponse:
        everyone.wait()  # raises unless all three are waiting together
        return FakeResponse(200, completion())

    monkeypatch.setattr(routing, "post_chat", post_chat)

    assert len(list(compare("Hi", count=3))) == 3


@pytest.mark.parametrize(
    ("prompt", "models", "count"),
    [
        (" ", None, 3),
        ("Hi", None, 1),
        ("Hi", None, 7),
        ("Hi", [ALPHA], 3),
        ("Hi", [ALPHA, "auto"], 3),
        ("Hi", [ALPHA, "paid/model"], 3),
    ],
)
def test_bad_requests_call_no_model(
    openrouter: FakeOpenRouter, prompt: str, models: list[str] | None, count: int
) -> None:
    with pytest.raises(InvalidRequestError):
        compare(prompt, models, count)

    assert openrouter.calls == []


def test_api_sends_a_line_for_each_model(
    client: TestClient, openrouter: FakeOpenRouter
) -> None:
    response = client.post("/api/compare", json={"prompt": "Hi", "count": 3})

    replies = [json.loads(line) for line in response.text.splitlines()]
    assert {reply["model"] for reply in replies} == {ALPHA, BETA, GAMMA}


def test_api_rejects_bad_requests(
    client: TestClient, openrouter: FakeOpenRouter
) -> None:
    for body in ({"prompt": "Hi", "count": 9}, {"prompt": "Hi", "models": ["x/y"]}):
        assert client.post("/api/compare", json=body).status_code == 400

    assert client.post("/api/compare", json={}).status_code in (400, 422)


def test_cli_prints_every_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer_by_model(monkeypatch, {GAMMA})

    main(["compare", "Hi", "--model", ALPHA, "--model", GAMMA])

    out = capsys.readouterr().out
    assert f"I am {ALPHA}" in out
    assert f"{GAMMA}, no answer" in out
