# Changelog

## 0.1.0

- The page takes the user's drawdowns from PERD's file manager with **Drawdowns**, as a JSON list of records. `calibrate` and `seeds` accept the file as the parameter `data`, and `tools/to_json.py` makes such a file from CSV.
- First version as a PERD workflow, ported from the well function example of genES-MDA by Valeria Todaro.
- The ES-MDA update runs in memory on numpy arrays instead of through text files and interactive prompts, and a fixed seed reproduces the original run.
- The last half of the drawdowns stays unseen by default and tests the forecast. An option restores the calibration on all observations of the original.
- The Cooper-Jacob straight line, a least-squares fit and the prior mean serve as benchmarks, and a 10 to 90 % band gives the uncertainty of the forecast.
- New operations stream observations one by one into the calibration, as a self-calibrating digital twin of a running pumping test.
