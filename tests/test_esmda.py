"""Tests of the method, including the reproduction of the original well function example."""

import builtins
import os
import runpy
import shutil
import sys

import numpy as np
import pytest

import esmda

Q, R = esmda.EXAMPLE_PUMPING_RATE, esmda.EXAMPLE_RADIUS


def test_the_theis_solution_matches_the_bundled_observations():
    test = esmda.example_test()
    model = esmda.theis_drawdown(esmda.EXAMPLE_TRANSMISSIVITY, esmda.EXAMPLE_STORATIVITY, test.times, Q, R)
    assert len(test) == 120
    assert np.max(np.abs(model - test.drawdowns)) < 5e-5  # the file rounds to four digits


def test_the_ensemble_form_matches_the_scalar_form():
    t = np.array([60.0, 600.0, 6000.0])
    members = esmda.theis_drawdown(np.array([8e-4, 1e-4]), np.array([2e-6, 1e-5]), t, Q, R)
    assert members.shape == (3, 2)
    assert np.allclose(members[:, 1], esmda.theis_drawdown(1e-4, 1e-5, t, Q, R))


def test_the_inflation_coefficients_follow_the_original():
    alphas = esmda.inflation_coefficients(4, 5.0)
    assert np.allclose(alphas, [156.0, 31.2, 6.24, 1.248])
    assert np.isclose(np.sum(1.0 / alphas), 1.0)
    assert np.allclose(esmda.inflation_coefficients(4, 1.0), 4.0)


def _original_run(tmp_path, seed):
    """Run the unchanged ES_MDA.py of the example with its default settings and a fixed seed."""
    folder = tmp_path / f"original_{seed}"
    shutil.copytree(esmda.EXAMPLE_FOLDER, folder, ignore=shutil.ignore_patterns("__pycache__"))
    here, path, ask = os.getcwd(), list(sys.path), builtins.input
    names = [name for name in sys.modules if name in ("Mod", "InputSettings", "Forward_model") or name.startswith("Tools")]
    saved = {name: sys.modules.pop(name) for name in names}
    try:
        os.chdir(folder)
        sys.path[:0] = [str(folder), ""]
        builtins.input = lambda *_: "y"
        np.random.seed(seed)
        return runpy.run_path(str(folder / "ES_MDA.py"), run_name="original")
    finally:
        os.chdir(here)
        sys.path[:] = path
        builtins.input = ask
        for name in [n for n in sys.modules if n in ("Mod", "InputSettings", "Forward_model") or n.startswith("Tools")]:
            del sys.modules[name]
        sys.modules.update(saved)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_port_reproduces_the_original_example(tmp_path, seed, capsys):
    original = _original_run(tmp_path, seed)
    capsys.readouterr()
    steps = list(esmda.calibrate(esmda.example_test(), Q, R, esmda.Settings(seed=seed)))
    ported = steps[-1].ensemble.mean(axis=1)
    # The original rounds parameters and drawdowns through text files, so the two differ slightly.
    assert np.allclose(ported, original["Xprev"].mean(axis=1), rtol=2e-3)
    assert np.allclose([s.rmse for s in steps], original["metrics_dict"]["RMSE_obs"], rtol=0.02, atol=5e-4)


def test_the_port_matches_the_original_exactly_with_its_rounding():
    test, settings = esmda.example_test(), esmda.Settings(seed=0)
    rng = np.random.RandomState(0)
    prior = esmda.prior_ensemble(settings, rng)
    errors = rng.normal(0.0, settings.error_sd, (len(test), settings.ensemble_size))
    to_text = np.vectorize(lambda value, form: float(form % value))

    def forward(x):
        x = to_text(x, "%.4e")
        return to_text(esmda.theis_drawdown(x[0], x[1], test.times, Q, R), "%.3e")

    steps = list(esmda.es_mda(forward, prior, test.drawdowns, errors, np.full(len(test), 1e-6), settings))
    # The values printed by the original example with np.random.seed(0).
    assert np.allclose(steps[-1].ensemble.mean(axis=1), [7.98821944e-04, 2.02873302e-06], rtol=1e-8)


def test_the_calibration_recovers_the_reference_solution():
    for seed in range(3):
        result = esmda.run(esmda.example_test(), Q, R, esmda.Settings(seed=seed), 0.5)
        score = result.scores[esmda.ESMDA]
        assert abs(score.transmissivity / 8e-4 - 1) < 0.01
        assert abs(score.storativity / 2e-6 - 1) < 0.03
        assert score.rmse_holdout < 1e-3
        assert result.scores[esmda.PRIOR].rmse_holdout > 0.03


def test_the_benchmarks_recover_the_reference_solution():
    test = esmda.example_test()
    T, S = esmda.cooper_jacob(test, Q, R)
    assert abs(T / 8e-4 - 1) < 0.005 and abs(S / 2e-6 - 1) < 0.01
    T, S = esmda.least_squares_fit(test, Q, R, (1e-4, 1e-5))
    assert abs(T / 8e-4 - 1) < 0.001 and abs(S / 2e-6 - 1) < 0.002


def test_the_band_covers_noisy_held_out_drawdowns():
    test = esmda.example_test(0.005, seed=7)
    result = esmda.run(test, Q, R, esmda.Settings(error_sd=0.005), 0.5)
    assert 0.65 <= result.coverage <= 0.95
    assert result.calibration_count == 60


def test_the_held_out_split():
    assert esmda.split_count(120, 0.5) == 60
    assert esmda.split_count(120, 0.0) == 120
    with pytest.raises(ValueError, match="holdout_fraction"):
        esmda.split_count(120, 0.95)
    with pytest.raises(ValueError, match="remain"):
        esmda.split_count(5, 0.5)


def test_tables_round_trip_and_bad_tables_are_named():
    test = esmda.example_test()
    back = esmda.read_test(esmda.table_of(test))
    assert np.allclose(back.times, test.times) and np.allclose(back.drawdowns, test.drawdowns)
    with pytest.raises(ValueError, match="columns"):
        esmda.read_test("t,s\n1,2\n")
    with pytest.raises(ValueError, match="increase"):
        esmda.read_test("time_s,drawdown_m\n1,0.1\n3,0.2\n2,0.3\n4,0.4\n")
    with pytest.raises(ValueError, match="positive"):
        esmda.read_test("time_s,drawdown_m\n0,0.1\n3,0.2\n4,0.3\n5,0.4\n")
    with pytest.raises(ValueError, match="Row 3"):
        esmda.read_test("time_s,drawdown_m\n1,0.1\n2,x\n4,0.3\n5,0.4\n")


def test_bad_settings_are_named():
    with pytest.raises(ValueError, match="ensemble_size"):
        esmda.Settings(ensemble_size=2).check()
    with pytest.raises(ValueError, match="transmissivity_min"):
        esmda.Settings(transmissivity_min=1e-2).check()
