from pathlib import Path

import pytest

from free_router.cli import main
from free_router.config import settings
from free_router.listing import find_models, format_models
from free_router.storage import write_json

MODELS = [
    {
        "id": "acme/small:free",
        "name": "Acme: Small",
        "context_length": 8000,
        "supported_parameters": ["tools"],
        "architecture": {"input_modalities": ["text"]},
    },
    {
        "id": "other/big:free",
        "name": "Other: Big Vision",
        "context_length": 262144,
        "supported_parameters": ["temperature"],
        "architecture": {"input_modalities": ["text", "image"]},
    },
    {"id": "acme/unknown:free"},
]


@pytest.fixture(autouse=True)
def models(data_dir: Path) -> None:
    write_json(settings.models_file, MODELS)


def ids(**filters: object) -> list[str]:
    return [model["id"] for model in find_models(**filters)]  # type: ignore[arg-type]


def test_largest_context_comes_first() -> None:
    assert ids() == ["other/big:free", "acme/small:free", "acme/unknown:free"]


def test_words_match_id_and_name() -> None:
    assert ids(words="VISION other") == ["other/big:free"]
    assert ids(words="nothing") == []


def test_abilities_follow_the_routing_rules() -> None:
    # A model without metadata is assumed to cope, as in routing.
    assert ids(tools=True) == ["acme/small:free", "acme/unknown:free"]
    assert ids(images=True) == ["other/big:free", "acme/unknown:free"]
    assert ids(context=10000) == ["other/big:free"]


def test_table_lines_up() -> None:
    assert format_models(find_models()).splitlines() == [
        "Model              Context  Can use",
        "other/big:free     262,144  images",
        "acme/small:free      8,000  tools",
        "acme/unknown:free        ?",
    ]


def test_command(capsys: pytest.CaptureFixture[str]) -> None:
    main(["models", "acme", "--tools"])
    out = capsys.readouterr().out
    assert "acme/small:free" in out
    assert "other/big:free" not in out

    main(["models", "missing"])
    assert capsys.readouterr().out == "No free model matches.\n"


def test_command_without_a_sync(capsys: pytest.CaptureFixture[str]) -> None:
    write_json(settings.models_file, [])

    with pytest.raises(SystemExit):
        main(["models"])

    assert "free-router sync" in capsys.readouterr().err
