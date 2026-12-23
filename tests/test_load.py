"""The load script measures what was put in: model time, queueing, tool time and errors."""

from load import run as load


def rows(*options: str) -> list[dict]:
    args = load.parser().parse_args(
        [
            "--box",
            "process",
            "--latency",
            "0.3",
            "--tokens",
            "20",
            "--tokens-per-second",
            "100",
            "--tool-delay",
            "0.2",
            *options,
        ]  # fmt: skip
    )
    return load.measure(args)


def test_it_measures_the_model_the_queue_and_the_gateway() -> None:
    (free,) = rows("--steps", "3", "--rounds", "1")
    (queued,) = rows("--steps", "3", "--rounds", "1", "--slots", "1")

    assert (free["runs"], free["errors"]) == (3, 0)
    assert 0.5 <= free["model_wait"]["p50"] < 0.9  # 0.3 s + 20 tokens at 100 per second
    assert queued["model_wait"]["p95"] >= 1.0  # the others wait for the one slot
    assert 0 <= free["gateway"]["p50"] < 0.2  # the tool's own 0.2 s is taken out
    assert free["box_start"]["p50"] > 0 and 1.2 <= free["run"]["p50"] < 3
    assert 0 < free["model_share"] < 1


def test_runs_that_fail_are_counted() -> None:
    (row,) = rows("--steps", "2", "--rounds", "1", "--timeout", "1")  # shorter than a run

    assert (row["runs"], row["errors"], row["error_codes"]) == (2, 2, ["time_limit"])


def test_percentiles_and_the_formula() -> None:
    values = [float(n) for n in range(1, 21)]
    assert (load.percentile(values, 0.5), load.percentile(values, 0.95)) == (10.0, 19.0)
    assert load.percentile([], 0.5) is None
    args = load.parser().parse_args(["--model-pods", "2", "--requests-per-pod", "8"])
    assert load.capacity(args, [{"model_share": 0.4}]).endswith("= 2 x 8 / 0.4 = 40")
