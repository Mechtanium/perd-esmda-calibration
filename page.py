"""The page of the ES-MDA calibration workflow, with the data and settings on the left.

The Calibration tab runs ``calibrate`` and compares ES-MDA with the Cooper-Jacob straight line on the held-out drawdowns. The Seeds tab repeats the run over several seeds. The Live tracking tab streams the observations one by one into ``track``.
"""

import perdlit as pl

import esmda
from user_files import read_once
from workflow import calibrate, seeds, track


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.1f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


# --------------------------------------------------------------------- sidebar
table, data, test, problem = "", None, None, None
with pl.sidebar:
    pl.header("Pumping test")
    source = pl.radio("Observations", ["Bundled example", "My file"], key="source")
    if source == "My file":
        data = pl.get_data(
            "Drawdowns", type="json", key="data", help="A list of records with the fields time_s (seconds since the start of pumping) and drawdown_m (metres). tools/to_json.py in the workflow's repository makes one from a CSV file."
        )
        if data is not None:
            test, problem = read_once(pl.session_state, data, esmda.read_test)
    else:
        noise_mm = pl.number_input(
            "Added noise (mm)", 0.0, 100.0, 0.0, 1.0, key="noise_mm", help="Gaussian noise added to the bundled drawdowns. The original example uses none."
        )
        noise_seed = pl.number_input("Noise seed", 0, 2**31 - 1, 7, 1, key="noise_seed")
        test = esmda.example_test(noise_mm / 1000.0, int(noise_seed))
        table = esmda.table_of(test) if noise_mm > 0 else ""
    rate_ls = pl.number_input("Pumping rate (L/s)", 0.001, 100000.0, 0.5, 0.1, key="rate_ls")
    radius = pl.number_input("Distance to the well (m)", 0.01, 100000.0, 15.0, 1.0, key="radius")

    pl.header("ES-MDA")
    ensemble_size = pl.number_input("Ensemble size", 3, 2000, 30, 1, key="ensemble_size")
    iterations = pl.number_input("Iterations", 1, 50, 4, 1, key="iterations")
    error_mm = pl.number_input(
        "Observation error (mm)", 0.001, 10000.0, 1.0, 0.5, key="error_mm", help="Standard deviation of the observation errors."
    )
    holdout_pct = pl.number_input(
        "Held-out share (%)", 0, 90, 50, 5, key="holdout_pct", help="The last observations stay unseen and test the forecast. 0 calibrates on all of them, as in the original."
    )
    seed = pl.number_input("Random seed", 0, 2**31 - 1, 0, 1, key="seed")
    with pl.expander("Prior and inflation"):
        log_t_min = pl.number_input("log10 T minimum (m²/s)", -12.0, 1.0, -5.0, 0.5, key="log_t_min")
        log_t_max = pl.number_input("log10 T maximum (m²/s)", -12.0, 1.0, -3.0, 0.5, key="log_t_max")
        log_s_min = pl.number_input("log10 S minimum", -12.0, 0.0, -6.0, 0.5, key="log_s_min")
        log_s_max = pl.number_input("log10 S maximum", -12.0, 0.0, -5.0, 0.5, key="log_s_max")
        alpha_geo = pl.number_input("Geometric ratio of the inflation coefficients", 0.01, 100.0, 5.0, 0.5, key="alpha_geo")
        inflation = pl.number_input("Ensemble inflation", 0.5, 2.0, 1.01, 0.01, key="inflation")

pumping_rate = rate_ls / 1000.0
error_sd = error_mm / 1000.0
holdout_fraction = holdout_pct / 100.0
common = {**({"table": table} if data is None else {"data": data}), "pumping_rate": pumping_rate, "radius": radius, "ensemble_size": ensemble_size, "iterations": iterations, "error_sd": error_sd}

# ------------------------------------------------------------------------ page
pl.title("ES-MDA calibration of a pumping test")
pl.markdown(
    "The ensemble smoother with multiple data assimilation fits the **transmissivity** $T$ and the **storativity** $S$ of a confined aquifer "
    "to the drawdowns at an observation point, through the Theis solution. The early drawdowns calibrate the model, and the later ones test its forecast."
)
if problem:
    pl.markdown(f"**The file cannot be used.** {problem}")
elif test is None:
    pl.caption("Choose a file with Drawdowns in the sidebar to begin.")

calibration_tab, seeds_tab, live_tab, data_tab = pl.tabs(["Calibration", "Seeds", "Live tracking", "Data"], key="tabs")

with calibration_tab:
    run = pl.button(
        "Calibrate",
        callable=calibrate,
        kwargs={
            **common,
            "alpha_geo": alpha_geo,
            "inflation": inflation,
            "transmissivity_min": 10.0**log_t_min,
            "transmissivity_max": 10.0**log_t_max,
            "storativity_min": 10.0**log_s_min,
            "storativity_max": 10.0**log_s_max,
            "holdout_fraction": holdout_fraction,
            "seed": seed,
        },
        key="calibrate",
        disabled=test is None,
    )
    run_line(run, "A calibration of the bundled example takes well under a second.")

    best = [(0, "score"), (7, esmda.ESMDA)]
    line = [(0, "score"), (7, esmda.COOPER_JACOB)]
    a, b, c, d = pl.columns(4)
    a.metric("ES-MDA T (m²/s)", run, field=2, fmt=".3e", where=best)
    b.metric("ES-MDA S", run, field=3, fmt=".3e", where=best)
    c.metric("ES-MDA held-out RMSE (m)", run, field=5, fmt=".5f", where=best)
    d.metric("Cooper-Jacob held-out RMSE (m)", run, field=5, fmt=".5f", where=line)
    pl.caption(
        "The bundled drawdowns come from $T$ = 8e-4 m²/s and $S$ = 2e-6. The Cooper-Jacob straight line is the simple benchmark. "
        "On these clean data it is as accurate as ES-MDA, and a least-squares fit is slightly better. ES-MDA adds an uncertainty band."
    )

    pl.subheader("Drawdown")
    pl.line_chart(
        run,
        x=1,
        y=[2, 3, 4, 5, 6],
        where=(0, "time"),
        labels=["Time since the start of pumping (s)", "Drawdown (m)"],
        legend=["Observed", "ES-MDA", "P10", "P90", "Cooper-Jacob"],
        x_scale="log",
        height=320,
        key="drawdown",
    )
    pl.subheader("Methods")
    pl.feed(
        run,
        fields=[7, 2, 3, 4, 5, 6],
        labels=["Method", "T (m²/s)", "S", "Calibration RMSE (m)", "Held-out RMSE (m)", "Band coverage"],
        where=(0, "score"),
        height=200,
        key="scores",
        empty="The scores appear after the calibration.",
    )
    pl.caption("The band coverage is the share of held-out drawdowns inside the 10 to 90 % band of ES-MDA, ideally near 0.8.")
    pl.subheader("Iterations")
    pl.line_chart(
        run,
        x=1,
        y=2,
        where=(0, "iteration"),
        labels=["Iteration", "RMSE of the entering ensemble mean (m)"],
        y_scale="log",
        height=220,
        key="iterations_chart",
    )

with seeds_tab:
    seed_count = pl.number_input("Seeds", 1, 100, 5, 1, key="seed_count")
    repeated = pl.button(
        "Repeat over seeds",
        callable=seeds,
        kwargs={**common, "holdout_fraction": holdout_fraction, "first_seed": seed, "seed_count": seed_count},
        key="seeds",
        disabled=test is None,
    )
    run_line(repeated, "Five seeds take about a second.")
    pl.progress(repeated, total=seed_count, field=1, where=(0, esmda.ESMDA))
    pl.feed(
        repeated,
        fields=[0, 1, 2, 3, 4, 5, 6],
        labels=["Method", "Seed", "T (m²/s)", "S", "Calibration RMSE (m)", "Held-out RMSE (m)", "Band coverage"],
        key="seed_rows",
        empty="The rows appear as the seeds finish. The benchmarks follow with seed -1.",
    )

with live_tab:
    pl.markdown(
        "The observations arrive one by one, as from a logger during the test. From the fifth one on, ES-MDA recalibrates on all drawdowns so far "
        "and forecasts the drawdown at the end of the test."
    )
    horizon_min = pl.number_input("Forecast time (min)", 1.0, 100000.0, 120.0, 10.0, key="horizon_min")
    rows = [(float(t), float(s)) for t, s in zip(test.times, test.drawdowns)] if test is not None else []
    live = pl.button(
        "Stream the observations",
        callable=track,
        args=[rows],
        kwargs={k: v for k, v in common.items() if k not in ("table", "data")} | {"horizon_s": horizon_min * 60.0, "seed": seed},
        key="track",
        disabled=test is None,
    )
    run_line(live, "Streaming the 120 bundled observations takes one to two seconds.")
    a, b, c = pl.columns(3)
    a.metric("T (m²/s)", live, field=2, fmt=".3e")
    b.metric("S", live, field=3, fmt=".3e")
    c.metric("Forecast drawdown (m)", live, field=4, fmt=".4f")
    pl.line_chart(
        live,
        x=0,
        y=[4, 5, 6],
        labels=["Time of the last observation (s)", "Forecast drawdown (m)"],
        legend=["Forecast", "P10", "P90"],
        height=260,
        key="live_forecast",
    )
    pl.line_chart(live, x=0, y=2, labels=["Time of the last observation (s)", "T (m²/s)"], height=200, key="live_t")

with data_tab:
    if test is not None:
        a, b, c = pl.columns(3)
        a.metric("Observations", len(test))
        b.metric("First time (s)", float(test.times[0]))
        c.metric("Last time (s)", float(test.times[-1]))
        pl.line_chart(
            [(float(t), float(s)) for t, s in zip(test.times, test.drawdowns)],
            labels=["Time (s)", "Drawdown (m)"],
            height=240,
            key="data_chart",
        )
    if source != "My file":
        pl.caption("The bundled drawdowns are the synthetic well function example of genES-MDA by Valeria Todaro, under the MIT licence.")
