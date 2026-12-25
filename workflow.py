"""ES-MDA calibration of a pumping test as a PERD workflow.

The operations calibrate the transmissivity and the storativity of a confined aquifer to observed drawdowns with the ensemble smoother with multiple data assimilation of genES-MDA. The method lives in ``esmda.py``. Importing this module reads no data and runs no calibration.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamInput, WorkflowStreamOutput, workflow

from user_files import table_of


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


async def _rows(items: Any) -> AsyncIterator[tuple[float, float]]:
    """The (time, drawdown) rows of an input stream, from an async or a plain iterable."""
    if hasattr(items, "__aiter__"):
        async for row in items:
            yield _row(row)
    else:
        for row in items:
            yield _row(row)


def _row(row: Any) -> tuple[float, float]:
    try:
        t, s = (float(value) for value in row)
    except (TypeError, ValueError):
        raise ValueError(f"Stream items must be pairs of time in seconds and drawdown in metres, not {row!r}.") from None
    if not (math.isfinite(t) and math.isfinite(s) and t > 0):
        raise ValueError(f"Stream items need a positive time and a finite drawdown, not ({t}, {s}).")
    return t, s


def _settings(**values: Any):
    import esmda

    settings = esmda.Settings(**values)
    settings.check()
    return settings


@workflow.unary
def example_table(noise_sd: float = 0.0, seed: int = 0) -> str:
    """The bundled pumping test of the genES-MDA well function example, as CSV text.

    The columns are time_s and drawdown_m, with one row per minute for two hours at 15 m from a well that pumps 0.5 L/s. The drawdowns follow the Theis solution with a transmissivity of 8e-4 m2/s and a storativity of 2e-6. A positive ``noise_sd`` adds Gaussian noise with that standard deviation in metres, drawn with ``seed``.
    """
    import esmda

    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must lie between 0 and 2**32 - 1, not {seed}.")
    return esmda.table_of(esmda.example_test(noise_sd, seed))


@workflow.unary
def drawdown(
    transmissivity: float = 8e-4,
    storativity: float = 2e-6,
    pumping_rate: float = 5e-4,
    radius: float = 15.0,
    minutes: int = 120,
) -> str:
    """The Theis drawdown for given aquifer properties, every minute, as CSV text with the columns time_s and drawdown_m.

    Units are m2/s for ``transmissivity``, m3/s for ``pumping_rate`` and m for ``radius``. The storativity has no unit.
    """
    import numpy as np

    import esmda

    esmda.check_well(pumping_rate, radius)
    esmda._check_range("transmissivity", transmissivity, 1e-12, 10.0)
    esmda._check_range("storativity", storativity, 1e-12, 1.0)
    esmda._check_range("minutes", minutes, 1, esmda.MAX_ROWS)
    times = np.arange(1, int(minutes) + 1) * 60.0
    values = esmda.theis_drawdown(transmissivity, storativity, times, pumping_rate, radius)
    return esmda.table_of(esmda.PumpingTest(times, values))


def _calibrate_rows(test, pumping_rate: float, radius: float, settings, holdout_fraction: float) -> Iterator[tuple]:
    import esmda

    for item in esmda.evaluate(test, pumping_rate, radius, settings, holdout_fraction):
        if isinstance(item, esmda.Step):
            T, S = (float(v) for v in item.ensemble.mean(axis=1))
            yield "iteration", item.iteration, item.rmse, T, S, item.alpha, 0.0, ""
            continue
        for rank, name in enumerate(esmda.METHODS, 1):
            s = item.scores[name]
            coverage = item.coverage if name == esmda.ESMDA else 0.0
            yield "score", rank, s.transmissivity, s.storativity, s.rmse_calibration, s.rmse_holdout, coverage, name
        for index, t in enumerate(test.times):
            split = "calibration" if index < item.calibration_count else "held-out"
            yield (
                "time",
                int(round(t)),
                float(test.drawdowns[index]),
                float(item.forecasts[esmda.ESMDA][index]),
                float(item.p10[index]),
                float(item.p90[index]),
                float(item.forecasts[esmda.COOPER_JACOB][index]),
                split,
            )


@workflow.output_stream
async def calibrate(
    table: str = "",
    pumping_rate: float = 5e-4,
    radius: float = 15.0,
    ensemble_size: int = 30,
    iterations: int = 4,
    alpha_geo: float = 5.0,
    inflation: float = 1.01,
    relaxation: float = 0.0,
    error_sd: float = 0.001,
    transmissivity_min: float = 1e-5,
    transmissivity_max: float = 1e-3,
    storativity_min: float = 1e-6,
    storativity_max: float = 1e-5,
    holdout_fraction: float = 0.5,
    seed: int = 0,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, int, float, float, float, float, float, str]:
    """Calibrate transmissivity and storativity to a pumping test with ES-MDA and score the forecast of the later drawdowns.

    ``table`` is CSV text with the columns time_s and drawdown_m. Empty, it stands for the bundled example. The early observations calibrate the model, and the last ``holdout_fraction`` of them stay unseen and test its forecast. A ``holdout_fraction`` of 0 calibrates on all observations, as in the original, and the held-out scores are then 0. The prior is uniform between the bounds, and ``error_sd`` is the standard deviation of the observation errors in metres. The Cooper-Jacob straight line, a least-squares fit of the Theis curve and the mean of the prior ensemble serve as benchmarks.

    The answers are rows of eight fields, and field 0 names their kind.

    - ``("iteration", iteration, RMSE of the entering ensemble mean (m), mean T, mean S, inflation coefficient, 0, "")``
    - ``("score", rank, T, S, calibration RMSE (m), held-out RMSE (m), coverage of the 10 to 90 % band, method)``
    - ``("time", time (s), observed (m), ES-MDA (m), P10 (m), P90 (m), Cooper-Jacob (m), split)``

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    import esmda

    esmda.check_well(pumping_rate, radius)
    settings = _settings(
        ensemble_size=ensemble_size,
        iterations=iterations,
        alpha_geo=alpha_geo,
        inflation=inflation,
        relaxation=relaxation,
        error_sd=error_sd,
        transmissivity_min=transmissivity_min,
        transmissivity_max=transmissivity_max,
        storativity_min=storativity_min,
        storativity_max=storativity_max,
        seed=seed,
    )
    test = await asyncio.to_thread(esmda.read_test, table)
    esmda.split_count(len(test), holdout_fraction)
    async for row in _from_thread(_calibrate_rows(test, pumping_rate, radius, settings, holdout_fraction)):
        yield row


def _seed_rows(test, pumping_rate: float, radius: float, base, holdout_fraction: float, seed_count: int) -> Iterator[tuple]:
    import dataclasses

    import esmda

    result = None
    for seed in range(base.seed, base.seed + seed_count):
        result = esmda.run(test, pumping_rate, radius, dataclasses.replace(base, seed=seed), holdout_fraction)
        s = result.scores[esmda.ESMDA]
        yield esmda.ESMDA, seed, s.transmissivity, s.storativity, s.rmse_calibration, s.rmse_holdout, result.coverage
    for name in (esmda.COOPER_JACOB, esmda.LEAST_SQUARES):
        s = result.scores[name]
        yield name, -1, s.transmissivity, s.storativity, s.rmse_calibration, s.rmse_holdout, 0.0


@workflow.output_stream
async def seeds(
    table: str = "",
    pumping_rate: float = 5e-4,
    radius: float = 15.0,
    ensemble_size: int = 30,
    iterations: int = 4,
    error_sd: float = 0.001,
    holdout_fraction: float = 0.5,
    first_seed: int = 0,
    seed_count: int = 5,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, int, float, float, float, float, float]:
    """Repeat the calibration of ``calibrate`` over several seeds, to show the spread that comes from the random ensemble.

    The other settings keep the defaults of the original example. The answers are ``(method, seed, T, S, calibration RMSE, held-out RMSE, coverage)``, one row per seed for ES-MDA and then one row for each deterministic benchmark with seed -1.

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    import esmda

    esmda.check_well(pumping_rate, radius)
    esmda._check_range("seed_count", seed_count, 1, 100)
    base = _settings(ensemble_size=ensemble_size, iterations=iterations, error_sd=error_sd, seed=first_seed)
    if first_seed + seed_count > 2**32:
        raise ValueError("first_seed plus seed_count must stay below 2**32.")
    test = await asyncio.to_thread(esmda.read_test, table)
    esmda.split_count(len(test), holdout_fraction)
    async for row in _from_thread(_seed_rows(test, pumping_rate, radius, base, holdout_fraction, seed_count)):
        yield row


@workflow.input_stream
async def calibrate_rows(
    rows: WorkflowStreamInput[float, float],
    pumping_rate: float = 5e-4,
    radius: float = 15.0,
    ensemble_size: int = 30,
    iterations: int = 4,
    error_sd: float = 0.001,
    seed: int = 0,
) -> str:
    """Calibrate on a stream of (time in s, drawdown in m) rows and return the estimates as JSON text.

    All rows calibrate the model, as in the original. The JSON holds the ES-MDA mean, its 10 and 90 % quantiles and the benchmarks, with the RMSE of each fit in metres.
    """
    import numpy as np

    import esmda

    esmda.check_well(pumping_rate, radius)
    settings = _settings(ensemble_size=ensemble_size, iterations=iterations, error_sd=error_sd, seed=seed)
    received = [row async for row in _rows(rows)]
    if len(received) < 4:
        raise ValueError(f"The stream needs at least 4 rows, received {len(received)}.")
    received.sort()
    times = np.array([t for t, _ in received])
    if np.any(np.diff(times) <= 0):
        raise ValueError("The stream holds two rows with the same time. Send each time once.")
    test = esmda.PumpingTest(times, np.array([s for _, s in received]))
    result = await asyncio.to_thread(esmda.run, test, pumping_rate, radius, settings, 0.0)
    final = result.steps[-1].ensemble
    answer = {
        "observations": len(test),
        "methods": {
            name: {"transmissivity": s.transmissivity, "storativity": s.storativity, "rmse": s.rmse_calibration}
            for name, s in result.scores.items()
        },
        "transmissivity_p10_p90": [float(v) for v in np.percentile(final[0], [10, 90])],
        "storativity_p10_p90": [float(v) for v in np.percentile(final[1], [10, 90])],
    }
    return json.dumps(answer)


@workflow.bi_di
async def track(
    rows: WorkflowStreamInput[float, float],
    pumping_rate: float = 5e-4,
    radius: float = 15.0,
    ensemble_size: int = 30,
    iterations: int = 4,
    error_sd: float = 0.001,
    horizon_s: float = 7200.0,
    min_rows: int = 5,
    seed: int = 0,
) -> WorkflowStreamOutput[float, float, float, float, float, float, float]:
    """Recalibrate after each new observation of a running pumping test, as a self-calibrating digital twin.

    Stream rows of (time in s, drawdown in m) in time order. From the row ``min_rows`` on, each row brings a fresh ES-MDA calibration on all rows so far. The answers are ``(time, observed, mean T, mean S, forecast drawdown at horizon_s, P10, P90)``, with the band from the ensemble and the observation error.
    """
    import numpy as np

    import esmda

    esmda.check_well(pumping_rate, radius)
    esmda._check_range("horizon_s", horizon_s, 1.0, 1e9)
    esmda._check_range("min_rows", min_rows, 4, 1000)
    settings = _settings(ensemble_size=ensemble_size, iterations=iterations, error_sd=error_sd, seed=seed)
    times: list[float] = []
    drawdowns: list[float] = []

    def step() -> tuple[float, float, float, float, float]:
        test = esmda.PumpingTest(np.array(times), np.array(drawdowns))
        *_, last = esmda.calibrate(test, pumping_rate, radius, settings)
        final = last.ensemble
        members = esmda.theis_drawdown(final[0], final[1], [horizon_s], pumping_rate, radius)[0]
        members = members + np.random.RandomState(settings.seed + 1).normal(0.0, error_sd, members.shape)
        T, S = (float(v) for v in final.mean(axis=1))
        forecast = float(esmda.theis_drawdown(T, S, horizon_s, pumping_rate, radius))
        p10, p90 = (float(v) for v in np.percentile(members, [10, 90]))
        return T, S, forecast, p10, p90

    async for t, s in _rows(rows):
        if times and t <= times[-1]:
            raise ValueError(f"Rows must arrive in time order, and {t} s follows {times[-1]} s.")
        if len(times) >= esmda.MAX_ROWS:
            raise ValueError(f"The stream exceeds {esmda.MAX_ROWS} rows. Thin the observations.")
        times.append(t)
        drawdowns.append(s)
        if len(times) >= min_rows:
            T, S, forecast, p10, p90 = await asyncio.to_thread(step)
            yield t, s, T, S, forecast, p10, p90
