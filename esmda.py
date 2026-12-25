r"""Calibration of a pumping test with the ensemble smoother with multiple data assimilation.

This module ports the ES-MDA update of genES-MDA by Valeria Todaro and co-authors (Computers & Geosciences, 2022) and the forward model of its well function example. It needs only numpy and scipy and imports without PERD.

The forward model is the Theis solution for the drawdown around a well that pumps at a constant rate from a confined aquifer.

.. math::

   s(t) = \frac{Q}{4 \pi T} W(u), \qquad u = \frac{r^2 S}{4 T t}, \qquad W(u) = -\mathrm{Ei}(-u)

where:

- :math:`s` is the drawdown in metres at the observation point
- :math:`Q` is the pumping rate in cubic metres per second
- :math:`T` is the transmissivity in square metres per second
- :math:`S` is the storativity, without unit
- :math:`r` is the distance between the well and the observation point in metres
- :math:`t` is the time since the start of pumping in seconds
- :math:`\mathrm{Ei}` is the exponential integral

The same line-source solution, with pressure instead of drawdown, describes the pressure drawdown of a well in an infinite reservoir in well testing.

ES-MDA updates an ensemble of parameter vectors :math:`N_a` times with inflated observation errors.

.. math::

   x_j^{a} = x_j + C_{xy} \left( C_{yy} + \alpha_i R \right)^{-1} \left( d + \sqrt{\alpha_i}\, \varepsilon_j - g(x_j) \right)

where:

- :math:`x_j` is the parameter vector of ensemble member :math:`j`, here the logarithms of :math:`T` and :math:`S`
- :math:`g(x_j)` is the forward model output of that member at the observation times
- :math:`C_{xy}` and :math:`C_{yy}` are the ensemble covariances of the parameters with the outputs and of the outputs
- :math:`R` is the covariance matrix of the observation errors
- :math:`d` is the vector of observations
- :math:`\varepsilon_j` is a random draw of observation errors with covariance :math:`R`
- :math:`\alpha_i` is the inflation coefficient of iteration :math:`i`, with :math:`\sum_i 1/\alpha_i = 1`
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent
EXAMPLE_FOLDER = ROOT / "Examples" / "Examples_book" / "Test1_WellFunction"
EXAMPLE_OBSERVATIONS = EXAMPLE_FOLDER / "Obs.txt"

#: Settings of the well function example of genES-MDA.
EXAMPLE_PUMPING_RATE = 5e-4  # m3/s
EXAMPLE_RADIUS = 15.0  # m
EXAMPLE_TRANSMISSIVITY = 8e-4  # m2/s, the reference solution in Par.txt
EXAMPLE_STORATIVITY = 2e-6  # the reference solution in Par.txt

COLUMNS = ("time_s", "drawdown_m")
MAX_ROWS = 5000

ESMDA = "ES-MDA"
COOPER_JACOB = "Cooper-Jacob"
LEAST_SQUARES = "Least squares"
PRIOR = "Prior mean"
METHODS = (ESMDA, COOPER_JACOB, LEAST_SQUARES, PRIOR)


# ------------------------------------------------------------------ forward model
def theis_drawdown(transmissivity, storativity, times, pumping_rate: float, radius: float) -> np.ndarray:
    """Drawdown of the Theis solution in metres.

    ``transmissivity`` and ``storativity`` may be numbers or arrays of ensemble members. The result has one row per time and one column per member, or one value per time for numbers.
    """
    from scipy.special import exp1

    t = np.asarray(times, dtype=float)
    T = np.asarray(transmissivity, dtype=float)
    S = np.asarray(storativity, dtype=float)
    if T.ndim == 0 and S.ndim == 0:
        u = radius**2 * S / (4.0 * T * t)
        return pumping_rate / (4.0 * math.pi * T) * exp1(u)
    u = radius**2 * S[None, :] / (4.0 * T[None, :] * t[:, None])
    # exp1(u) equals -Ei(-u), the form of the original forward model.
    return pumping_rate / (4.0 * math.pi * T[None, :]) * exp1(u)


# --------------------------------------------------------------------- observations
@dataclass(frozen=True)
class PumpingTest:
    """Observed drawdowns at one observation point."""

    times: np.ndarray
    drawdowns: np.ndarray

    def __len__(self) -> int:
        return len(self.times)


def example_test(noise_sd: float = 0.0, seed: int = 0) -> PumpingTest:
    """The observations of the well function example of genES-MDA.

    The file holds the drawdown of the reference solution every minute for two hours, rounded to four digits. A positive ``noise_sd`` adds Gaussian noise with that standard deviation in metres, drawn with ``seed``.
    """
    if not (math.isfinite(noise_sd) and 0.0 <= noise_sd <= 1.0):
        raise ValueError(f"noise_sd must lie between 0 and 1 m, not {noise_sd}.")
    data = np.atleast_2d(np.loadtxt(EXAMPLE_OBSERVATIONS, dtype=float))
    times, drawdowns = data[:, 3].copy(), data[:, 4].copy()
    if noise_sd > 0:
        drawdowns = drawdowns + np.random.default_rng(seed).normal(0.0, noise_sd, len(drawdowns))
    return PumpingTest(times, drawdowns)


def read_test(table: str) -> PumpingTest:
    """Observations from a CSV text with the columns time_s and drawdown_m.

    An empty text stands for the bundled example.
    """
    if not table.strip():
        return example_test()
    rows = list(csv.reader(io.StringIO(table.strip())))
    header = [name.strip().lower() for name in rows[0]]
    if not set(COLUMNS) <= set(header):
        raise ValueError(f"The table needs the columns {', '.join(COLUMNS)} in its first row, found {', '.join(header)}.")
    t_col, s_col = header.index(COLUMNS[0]), header.index(COLUMNS[1])
    times, drawdowns = [], []
    for number, row in enumerate(rows[1:], start=2):
        if not row or not any(cell.strip() for cell in row):
            continue
        try:
            times.append(float(row[t_col]))
            drawdowns.append(float(row[s_col]))
        except (ValueError, IndexError):
            raise ValueError(f"Row {number} of the table needs numbers for time_s and drawdown_m.") from None
    t, s = np.array(times), np.array(drawdowns)
    if len(t) < 4:
        raise ValueError(f"The table needs at least 4 observations, found {len(t)}.")
    if len(t) > MAX_ROWS:
        raise ValueError(f"The table has {len(t)} observations. Thin it to at most {MAX_ROWS}.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(s))):
        raise ValueError("The table holds a missing or infinite value. Remove that row.")
    if np.any(t <= 0):
        raise ValueError("Times must be positive, in seconds since the start of pumping.")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Times must increase from row to row without repeats. Sort the table by time_s.")
    return PumpingTest(t, s)


def table_of(test: PumpingTest) -> str:
    """The CSV text of a pumping test."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for t, s in zip(test.times, test.drawdowns):
        writer.writerow([f"{t:g}", f"{s:.6g}"])
    return out.getvalue()


# ------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class Settings:
    """Settings of ES-MDA, with the defaults of the well function example."""

    ensemble_size: int = 30
    iterations: int = 4
    alpha_geo: float = 5.0
    inflation: float = 1.01
    relaxation: float = 0.0
    error_sd: float = 1e-3
    transmissivity_min: float = 1e-5
    transmissivity_max: float = 1e-3
    storativity_min: float = 1e-6
    storativity_max: float = 1e-5
    seed: int = 0

    def check(self) -> None:
        _check_range("ensemble_size", self.ensemble_size, 3, 2000)
        _check_range("iterations", self.iterations, 1, 50)
        _check_range("alpha_geo", self.alpha_geo, 0.01, 100.0)
        _check_range("inflation", self.inflation, 0.5, 2.0)
        _check_range("relaxation", self.relaxation, 0.0, 0.99)
        _check_range("error_sd", self.error_sd, 1e-9, 10.0)
        _check_range("seed", self.seed, 0, 2**32 - 1)
        _check_range("transmissivity_min", self.transmissivity_min, 1e-12, 10.0)
        _check_range("transmissivity_max", self.transmissivity_max, 1e-12, 10.0)
        _check_range("storativity_min", self.storativity_min, 1e-12, 1.0)
        _check_range("storativity_max", self.storativity_max, 1e-12, 1.0)
        if self.transmissivity_min >= self.transmissivity_max:
            raise ValueError("transmissivity_min must be smaller than transmissivity_max.")
        if self.storativity_min >= self.storativity_max:
            raise ValueError("storativity_min must be smaller than storativity_max.")


def _check_range(name: str, value: float, low: float, high: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low:g} and {high:g}, not {value}.")


def check_well(pumping_rate: float, radius: float) -> None:
    _check_range("pumping_rate", pumping_rate, 1e-9, 100.0)
    _check_range("radius", radius, 1e-3, 1e5)


def inflation_coefficients(iterations: int, alpha_geo: float) -> np.ndarray:
    """The coefficients of the original, a geometric series whose inverses add up to one.

    A ratio ``alpha_geo`` of 1 gives the constant coefficients of the classic ES-MDA.
    """
    al = np.ones(iterations)
    for i in range(1, iterations):
        al[i] = al[i - 1] / alpha_geo
    return al * np.sum(1.0 / al)


# --------------------------------------------------------------------------- ES-MDA
@dataclass(frozen=True)
class Step:
    """The state after one ES-MDA iteration.

    ``rmse`` belongs to the ensemble mean of the predictions that entered the iteration, as in the metrics of the original. ``ensemble`` holds the updated members in physical units, one row per parameter.
    """

    iteration: int
    alpha: float
    rmse: float
    ensemble: np.ndarray


def es_mda(
    forward: Callable[[np.ndarray], np.ndarray],
    prior: np.ndarray,
    observations: np.ndarray,
    errors: np.ndarray,
    error_variance: np.ndarray,
    settings: Settings,
) -> Iterator[Step]:
    """Run the ES-MDA loop of genES-MDA with a log transform of the parameters.

    ``forward`` maps an ensemble in physical units (parameters by members) to predictions (observations by members). ``errors`` is the draw of observation errors with one row per observation and one column per member, reused at all iterations as in the original.
    """
    obs = np.asarray(observations, dtype=float)[:, None]
    ens = prior.shape[1]
    R = np.diag(np.asarray(error_variance, dtype=float))
    x = np.array(prior, dtype=float)
    alphas = inflation_coefficients(settings.iterations, settings.alpha_geo)
    for i, alpha in enumerate(alphas):
        pred = forward(x)
        rmse = float(np.sqrt(np.mean((obs[:, 0] - pred.mean(axis=1)) ** 2)))
        z = np.log(x)
        qx = z - z.mean(axis=1, keepdims=True)
        qy = pred - pred.mean(axis=1, keepdims=True)
        cxy = qx @ qy.T / (ens - 1)
        cyy = qy @ qy.T / (ens - 1)
        gain = np.linalg.solve(cyy + alpha * R, cxy.T).T
        z_new = z + gain @ (obs + math.sqrt(alpha) * errors - pred)
        z_new = (1 - settings.relaxation) * z_new + settings.relaxation * z
        if settings.inflation != 1.0:
            mean = z_new.mean(axis=1, keepdims=True)
            z_new = mean + settings.inflation * (z_new - mean)
        x = np.exp(z_new)
        yield Step(i + 1, float(alpha), rmse, x.copy())


def prior_ensemble(settings: Settings, rng: np.random.RandomState) -> np.ndarray:
    """Uniform draws of transmissivity and storativity, in the order of the original.

    The bounds go to the generator in the order of the original example, maximum first, so that a seed gives the same members as genES-MDA after ``np.random.seed``.
    """
    n = settings.ensemble_size
    t = rng.uniform(low=settings.transmissivity_max, high=settings.transmissivity_min, size=n)
    s = rng.uniform(low=settings.storativity_max, high=settings.storativity_min, size=n)
    return np.vstack([t, s])


def calibrate(test: PumpingTest, pumping_rate: float, radius: float, settings: Settings) -> Iterator[Step]:
    """Calibrate transmissivity and storativity to a pumping test with ES-MDA."""
    settings.check()
    check_well(pumping_rate, radius)
    rng = np.random.RandomState(settings.seed)
    prior = prior_ensemble(settings, rng)
    n_obs, ens = len(test), settings.ensemble_size
    errors = rng.normal(0.0, settings.error_sd, size=(n_obs, ens))
    variance = np.full(n_obs, settings.error_sd**2)

    def forward(x: np.ndarray) -> np.ndarray:
        return theis_drawdown(x[0], x[1], test.times, pumping_rate, radius)

    yield from es_mda(forward, prior, test.drawdowns, errors, variance, settings)


# ------------------------------------------------------------------------ benchmarks
def cooper_jacob(test: PumpingTest, pumping_rate: float, radius: float) -> tuple[float, float]:
    r"""Transmissivity and storativity from the straight-line method of Cooper and Jacob.

    A least-squares line :math:`s = a + b \ln t` through the drawdowns gives :math:`T = Q / (4 \pi b)` and :math:`S = 2.25\, T t_0 / r^2` with :math:`t_0 = e^{-a/b}`. The fit is repeated on the points with :math:`u \le 0.05`, where the straight line holds, when at least three such points exist.
    """
    t, s = test.times, test.drawdowns
    use = np.ones(len(t), dtype=bool)
    T = S = float("nan")
    for _ in range(2):
        b, a = np.polyfit(np.log(t[use]), s[use], 1)
        if not b > 0:
            raise ValueError("The drawdowns do not increase with time, so the straight-line method cannot fit them.")
        T = pumping_rate / (4.0 * math.pi * b)
        S = 2.25 * T * math.exp(-a / b) / radius**2
        valid = radius**2 * S / (4.0 * T * t) <= 0.05
        if valid.sum() < 3 or np.array_equal(valid, use):
            break
        use = valid
    return float(T), float(S)


def least_squares_fit(test: PumpingTest, pumping_rate: float, radius: float, start: tuple[float, float]) -> tuple[float, float]:
    """Transmissivity and storativity from a nonlinear least-squares fit of the Theis curve in log space."""
    from scipy.optimize import least_squares

    def residuals(z: np.ndarray) -> np.ndarray:
        return theis_drawdown(math.exp(z[0]), math.exp(z[1]), test.times, pumping_rate, radius) - test.drawdowns

    fit = least_squares(residuals, np.log(np.asarray(start, dtype=float)), method="lm", xtol=1e-12, ftol=1e-12)
    return float(math.exp(fit.x[0])), float(math.exp(fit.x[1]))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2))) if len(a) else 0.0


# ------------------------------------------------------------------------ evaluation
@dataclass(frozen=True)
class Score:
    method: str
    transmissivity: float
    storativity: float
    rmse_calibration: float
    rmse_holdout: float


@dataclass
class Evaluation:
    """The result of a calibration on the early observations and a forecast of the later ones."""

    calibration_count: int
    steps: list[Step]
    scores: dict[str, Score]
    forecasts: dict[str, np.ndarray]
    p10: np.ndarray
    p90: np.ndarray
    coverage: float
    test: PumpingTest = field(repr=False)


def split_count(n: int, holdout_fraction: float) -> int:
    """The number of early observations that calibrate the model."""
    _check_range("holdout_fraction", holdout_fraction, 0.0, 0.9)
    n_cal = n - int(round(n * holdout_fraction))
    if n_cal < 4:
        raise ValueError(f"Only {n_cal} observations would remain for the calibration. Lower holdout_fraction or add observations.")
    if holdout_fraction > 0 and n_cal == n:
        raise ValueError("holdout_fraction is too small to hold out a single observation. Raise it or set it to 0.")
    return n_cal


def evaluate(
    test: PumpingTest,
    pumping_rate: float,
    radius: float,
    settings: Settings,
    holdout_fraction: float = 0.5,
) -> Iterator[Step | Evaluation]:
    """Calibrate on the early observations, forecast the later ones and compare with the benchmarks.

    The steps of ES-MDA come first and the evaluation last. With ``holdout_fraction`` 0 all observations calibrate the model, as in the original, and the held-out scores are 0.
    """
    settings.check()
    check_well(pumping_rate, radius)
    n_cal = split_count(len(test), holdout_fraction)
    early = PumpingTest(test.times[:n_cal], test.drawdowns[:n_cal])
    steps: list[Step] = []
    for step in calibrate(early, pumping_rate, radius, settings):
        steps.append(step)
        yield step
    final = steps[-1].ensemble
    t_est, s_est = (float(v) for v in final.mean(axis=1))
    rng = np.random.RandomState(settings.seed)
    prior = prior_ensemble(settings, rng)
    t_prior, s_prior = (float(v) for v in prior.mean(axis=1))
    t_cj, s_cj = cooper_jacob(early, pumping_rate, radius)
    t_ls, s_ls = least_squares_fit(early, pumping_rate, radius, (t_cj, s_cj))
    estimates = {ESMDA: (t_est, s_est), COOPER_JACOB: (t_cj, s_cj), LEAST_SQUARES: (t_ls, s_ls), PRIOR: (t_prior, s_prior)}
    forecasts = {name: theis_drawdown(T, S, test.times, pumping_rate, radius) for name, (T, S) in estimates.items()}
    members = theis_drawdown(final[0], final[1], test.times, pumping_rate, radius)
    # The band holds the observation error too, so that it can be compared with noisy observations.
    members = members + np.random.RandomState(settings.seed + 1).normal(0.0, settings.error_sd, members.shape)
    p10, p90 = np.percentile(members, 10, axis=1), np.percentile(members, 90, axis=1)
    late = slice(n_cal, None)
    observed = test.drawdowns
    scores = {
        name: Score(name, T, S, rmse(observed[:n_cal], forecasts[name][:n_cal]), rmse(observed[late], forecasts[name][late]))
        for name, (T, S) in estimates.items()
    }
    inside = (observed[late] >= p10[late]) & (observed[late] <= p90[late])
    coverage = float(inside.mean()) if inside.size else 0.0
    yield Evaluation(n_cal, steps, scores, forecasts, p10, p90, coverage, test)


def run(test: PumpingTest, pumping_rate: float, radius: float, settings: Settings = Settings(), holdout_fraction: float = 0.5) -> Evaluation:
    """The evaluation of :func:`evaluate` without its intermediate steps."""
    *_, result = evaluate(test, pumping_rate, radius, settings, holdout_fraction)
    assert isinstance(result, Evaluation)
    return result
