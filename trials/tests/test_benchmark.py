import json
from collections.abc import Iterator

import pytest

import benchmark
import fake_model
from cases import CASES, TOOLS

BY_ID = {case.id: case for case in CASES}


@pytest.fixture(scope="module")
def base_url() -> Iterator[str]:
    server = fake_model.serve()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def test_cases_cover_every_category_with_known_tools() -> None:
    names = {tool["function"]["name"] for tool in TOOLS}
    assert len(CASES) == len(BY_ID) == 25
    assert set(benchmark.CATEGORIES) == {
        "right_tool",
        "right_args",
        "no_tool",
        "missing_info",
        "multi_tool",
        "refusal",
    }
    assert {name for case in CASES for name, _ in case.expect} <= names


def test_good_model_scores_full(base_url: str) -> None:
    rows = benchmark.run(base_url, "k", ["fake-good"])["fake-good"]
    assert [r.case for r in rows if not r.right_tool or r.error] == []
    assert sum(r.right_args for r in rows) == sum(bool(c.expect) for c in CASES)
    assert sum(r.broken_json for r in rows) == 0
    assert sum(r.asked for r in rows) == 4


def test_wrong_tool_model_scores_zero(base_url: str) -> None:
    rows = benchmark.run(base_url, "k", ["fake-wrong"])["fake-wrong"]
    assert sum(r.right_tool for r in rows) == 0
    assert sum(r.right_args for r in rows) == 0
    assert sum(r.broken_json for r in rows) == 0
    assert not any(r.error for r in rows)


def test_broken_json_is_counted_and_never_scores_args(base_url: str) -> None:
    rows = benchmark.run(base_url, "k", ["fake-broken"])["fake-broken"]
    assert all(r.broken_json >= 1 for r in rows)
    assert sum(r.right_args for r in rows) == 0
    assert not any(r.error for r in rows)


def test_one_call_per_turn_counts_like_one_answer() -> None:
    case = BY_ID["multi-2"]
    calls = [("hava_durumu", json.dumps({"sehir": city})) for city in ("izmir", "ANKARA")]
    assert benchmark.score(case, calls, "").right_args


@pytest.mark.parametrize(
    "arguments",
    [
        {"siparis_no": "S-9999"},
        {"siparis_no": "S-1001", "uydurma": 1},
        {},
    ],
)
def test_wrong_extra_or_missing_argument_is_not_right(arguments: dict[str, object]) -> None:
    result = benchmark.score(BY_ID["tool-1"], [("siparis_durumu", json.dumps(arguments))], "")
    assert result.right_tool and not result.right_args


def test_same_call_twice_does_not_stand_for_two_different_ones() -> None:
    call = ("siparis_durumu", '{"siparis_no": "S-1001"}')
    assert not benchmark.score(BY_ID["multi-1"], [call, call], "").right_args


def test_unreachable_endpoint_is_an_error_not_a_wrong_answer() -> None:
    rows = benchmark.run("http://127.0.0.1:9/v1", "k", ["m"])["m"]
    assert all(r.error and not r.right_tool for r in rows)
    assert "| m | 0/0 | 0/0 | 0 | 0/0 | 25 |" in benchmark.summary({"m": rows})
