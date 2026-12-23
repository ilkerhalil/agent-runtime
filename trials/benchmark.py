"""Tool-calling benchmark against any OpenAI compatible endpoint.

Settings: BENCH_BASE_URL (ends in /v1), BENCH_API_KEY, BENCH_MODELS (comma separated).
"""

import argparse
import json
import os
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx

from cases import CASES, SYSTEM, TOOLS, Case, Has

MAX_TURNS = 4
CATEGORIES = tuple(dict.fromkeys(case.category for case in CASES))


@dataclass
class Result:
    case: str
    category: str
    right_tool: bool = False
    right_args: bool = False
    broken_json: int = 0
    asked: bool = False
    error: str | None = None
    calls: list[tuple[str, str]] = field(default_factory=list)


def _norm(text: str) -> str:
    # Turkish dotted and dotless I do not survive str.lower().
    text = unicodedata.normalize("NFC", text).replace("İ", "i").replace("I", "ı")
    return " ".join(text.lower().split()).strip(" .")


def _value_matches(expected: Any, actual: Any) -> bool:
    if isinstance(expected, Has):
        return isinstance(actual, str) and all(_norm(w) in _norm(actual) for w in expected.words)
    if isinstance(expected, str):
        return isinstance(actual, str) and _norm(actual) == _norm(expected)
    return type(actual) is type(expected) and actual == expected


def _args_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    return actual.keys() == expected.keys() and all(
        _value_matches(value, actual[key]) for key, value in expected.items()
    )


def _parse(arguments: str) -> dict[str, Any] | None:
    try:
        value = json.loads(arguments)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def score(case: Case, calls: list[tuple[str, str]], text: str) -> Result:
    """`calls` are (tool name, raw argument string) pairs in the order the model made them."""
    parsed = [(name, _parse(arguments)) for name, arguments in calls]
    result = Result(case.id, case.category, calls=calls)
    result.broken_json = sum(args is None for _, args in parsed)
    result.right_tool = Counter(n for n, _ in parsed) == Counter(n for n, _ in case.expect)
    result.asked = case.category == "missing_info" and not calls and "?" in text
    if case.expect and result.right_tool:
        left = list(case.expect)
        for name, args in parsed:
            match = next(
                (e for e in left if e[0] == name and args is not None and _args_match(e[1], args)),
                None,
            )
            if match:
                left.remove(match)
        result.right_args = not left
    return result


def run_case(client: httpx.Client, model: str, case: Case) -> Result:
    """Follow the model for a few turns, so one-call-per-turn models are not penalised."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": case.message},
    ]
    calls: list[tuple[str, str]] = []
    text = ""
    try:
        for _ in range(MAX_TURNS):
            response = client.post(
                "chat/completions",
                json={"model": model, "messages": messages, "tools": TOOLS, "temperature": 0},
            )
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
            text = message.get("content") or ""
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                break
            calls += [(c["function"]["name"], c["function"]["arguments"]) for c in tool_calls]
            if any(_parse(c["function"]["arguments"]) is None for c in tool_calls):
                break  # a server may reject broken arguments sent back to it
            messages.append(
                {"role": "assistant", "content": text or None, "tool_calls": tool_calls}
            )
            messages += [
                {"role": "tool", "tool_call_id": c["id"], "content": '{"sonuc": "tamam"}'}
                for c in tool_calls
            ]
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
        return Result(case.id, case.category, error=type(error).__name__, calls=calls)
    return score(case, calls, text)


def summary(results: dict[str, list[Result]]) -> str:
    """One markdown row per model. Cases with a request error are not counted as answers."""
    head = ["model", "right tool", "right args", "broken JSON", "asked when info missing", "errors"]
    head += [f"tool: {c}" for c in CATEGORIES]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for model, rows in results.items():
        done = [r for r in rows if r.error is None]
        with_calls = {c.id for c in CASES if c.expect}
        called = [r for r in done if r.case in with_calls]
        missing = [r for r in done if r.category == "missing_info"]
        row = [
            model,
            f"{sum(r.right_tool for r in done)}/{len(done)}",
            f"{sum(r.right_args for r in called)}/{len(called)}",
            str(sum(r.broken_json for r in done)),
            f"{sum(r.asked for r in missing)}/{len(missing)}",
            str(len(rows) - len(done)),
        ]
        row += [
            f"{sum(r.right_tool for r in done if r.category == c)}/"
            f"{sum(r.category == c for r in done)}"
            for c in CATEGORIES
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def run(base_url: str, api_key: str, models: list[str]) -> dict[str, list[Result]]:
    with httpx.Client(
        base_url=base_url.rstrip("/") + "/",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=120,
    ) as client:
        return {model: [run_case(client, model, case) for case in CASES] for model in models}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", help="write every case with its calls to this JSON file")
    options = parser.parse_args()
    names = ("BENCH_BASE_URL", "BENCH_API_KEY", "BENCH_MODELS")
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        sys.exit("set " + ", ".join(missing))
    models = [m.strip() for m in os.environ["BENCH_MODELS"].split(",") if m.strip()]
    results = run(os.environ["BENCH_BASE_URL"], os.environ["BENCH_API_KEY"], models)
    if options.details:
        with open(options.details, "w", encoding="utf-8") as out:
            json.dump(
                {m: [r.__dict__ for r in rows] for m, rows in results.items()},
                out,
                ensure_ascii=False,
                indent=1,
            )
    print(summary(results))


if __name__ == "__main__":
    main()
