"""Tests of the operations, called as the worker calls them."""

import asyncio
import json

import pytest

import esmda
import workflow


def collect(stream):
    async def run():
        return [row async for row in stream]

    return asyncio.run(run())


async def items(rows):
    for row in rows:
        yield row


def test_the_example_table_is_the_bundled_test():
    table = workflow.example_table()
    assert table.splitlines()[0] == "time_s,drawdown_m"
    assert len(table.splitlines()) == 121
    noisy = workflow.example_table(noise_sd=0.01, seed=3)
    assert noisy != table


def test_the_drawdown_operation_follows_theis():
    table = workflow.drawdown(minutes=10)
    test = esmda.read_test(table)
    assert len(test) == 10
    assert abs(test.drawdowns[0] - 0.2726) < 1e-4


def test_calibrate_streams_iterations_scores_and_times():
    rows = collect(workflow.calibrate())
    kinds = [row[0] for row in rows]
    assert kinds.count("iteration") == 4 and kinds.count("score") == 4 and kinds.count("time") == 120
    assert all(len(row) == 8 for row in rows)
    scores = {row[7]: row for row in rows if row[0] == "score"}
    assert abs(scores[esmda.ESMDA][2] / 8e-4 - 1) < 0.01
    assert scores[esmda.ESMDA][5] < 1e-3
    assert scores[esmda.ESMDA][5] < scores[esmda.PRIOR][5]
    splits = [row[7] for row in rows if row[0] == "time"]
    assert splits.count("calibration") == 60 and splits.count("held-out") == 60
    types = (str, int, float, float, float, float, float, str)
    assert all(isinstance(value, kind) for row in rows for value, kind in zip(row, types))


def test_calibrate_with_the_original_procedure_uses_all_observations():
    rows = collect(workflow.calibrate(holdout_fraction=0.0))
    assert all(row[7] == "calibration" for row in rows if row[0] == "time")


def test_seeds_report_one_row_per_seed_and_the_benchmarks():
    rows = collect(workflow.seeds(seed_count=3))
    assert [row[1] for row in rows] == [0, 1, 2, -1, -1]
    assert rows[3][0] == esmda.COOPER_JACOB
    assert all(abs(row[2] / 8e-4 - 1) < 0.01 for row in rows)


def test_calibrate_rows_returns_json():
    test = esmda.example_test()
    answer = json.loads(asyncio.run(workflow.calibrate_rows(items(zip(test.times, test.drawdowns)))))
    assert answer["observations"] == 120
    assert abs(answer["methods"][esmda.ESMDA]["transmissivity"] / 8e-4 - 1) < 0.01


def test_track_recalibrates_after_each_row():
    test = esmda.example_test()
    rows = collect(workflow.track(items(list(zip(test.times, test.drawdowns))[:20])))
    assert len(rows) == 16
    final = rows[-1]
    assert abs(final[4] - test.drawdowns[-1]) < 0.01  # forecast of the drawdown at two hours
    assert final[5] <= final[4] <= final[6]


def test_bad_arguments_name_the_problem():
    with pytest.raises(ValueError, match="pumping_rate"):
        collect(workflow.calibrate(pumping_rate=-1.0))
    with pytest.raises(ValueError, match="columns"):
        collect(workflow.calibrate(table="a,b\n1,2\n"))
    with pytest.raises(ValueError, match="holdout_fraction"):
        collect(workflow.calibrate(holdout_fraction=0.99))
    with pytest.raises(ValueError, match="time order"):
        collect(workflow.track(items([(60.0, 0.27), (30.0, 0.2)]), min_rows=4))
    with pytest.raises(ValueError, match="at least 4"):
        asyncio.run(workflow.calibrate_rows(items([(60.0, 0.27)])))
