# ES-MDA Model Calibration

This workflow calibrates a physical model to observations with the ensemble smoother with multiple data assimilation (ES-MDA). The model is the Theis solution for a well that pumps at a constant rate from a confined aquifer, and the calibration estimates the transmissivity $T$ and the storativity $S$ from the drawdowns at an observation point. The same line-source solution, written for pressure, describes the pressure drawdown of a well in an infinite reservoir in well testing.

The workflow is a port of the well function example of [genES-MDA](https://github.com/ValeriaTodaro/genES-MDA) by Valeria Todaro, Marco D'Oria, Maria Giovanna Tanda and J. Jaime Gómez-Hernández, released under the MIT licence. Please cite their paper when you use it.

> Todaro, V., D'Oria, M., Tanda, M. G. and Gómez-Hernández, J. J. (2022). genES-MDA: a generic open-source software package to solve inverse problems via the Ensemble Smoother with Multiple Data Assimilation. Computers & Geosciences, 167, 105210. https://doi.org/10.1016/j.cageo.2022.105210

## Method

The forward model gives the drawdown $s$ at a distance $r$ from the well at a time $t$ after the start of pumping.

$$s(t) = \frac{Q}{4 \pi T} W(u), \qquad u = \frac{r^2 S}{4 T t}, \qquad W(u) = -\mathrm{Ei}(-u)$$

where:

- $Q$ is the pumping rate in m³/s
- $T$ is the transmissivity in m²/s
- $S$ is the storativity, without unit
- $\mathrm{Ei}$ is the exponential integral

ES-MDA starts from an ensemble of parameter vectors drawn from a uniform prior and updates all members $N_a$ times. The update works on the logarithms of $T$ and $S$, as in the original example.

$$x_j^{a} = x_j + C_{xy} \left( C_{yy} + \alpha_i R \right)^{-1} \left( d + \sqrt{\alpha_i}\, \varepsilon_j - g(x_j) \right)$$

where:

- $x_j$ is the parameter vector of member $j$
- $g(x_j)$ is the drawdown that the model predicts for that member
- $C_{xy}$ and $C_{yy}$ are the ensemble covariances of parameters and predictions and of the predictions
- $R$ is the covariance matrix of the observation errors and $\varepsilon_j$ a random draw of those errors
- $d$ is the vector of observed drawdowns
- $\alpha_i$ is the inflation coefficient of iteration $i$, from a geometric series with $\sum_i 1/\alpha_i = 1$

The defaults follow the original example, with 30 members, 4 iterations, a geometric ratio of 5, an ensemble inflation of 1.01, an observation error of 1 mm and a prior between $10^{-5}$ and $10^{-3}$ m²/s for $T$ and between $10^{-6}$ and $10^{-5}$ for $S$.

## Operations

| Operation | Kind | Purpose |
| --- | --- | --- |
| `calibrate` | output stream | Calibrates on the early drawdowns, forecasts the later ones and scores ES-MDA beside the benchmarks |
| `seeds` | output stream | Repeats the calibration over several seeds |
| `track` | bidirectional stream | Recalibrates after each new observation of a running test and forecasts the drawdown at a chosen time |
| `calibrate_rows` | input stream | Calibrates on a stream of observations and returns the estimates as JSON text |
| `example_table` | unary | Returns the bundled observations as CSV text, with optional added noise |
| `drawdown` | unary | Returns the Theis drawdown for given aquifer properties |

Tables are CSV text with the columns `time_s` (seconds since the start of pumping) and `drawdown_m` (metres). An empty table stands for the bundled example. The method itself lives in `esmda.py` and imports without PERD.

## A file of your own

On the page, choose **My file** and press **Drawdowns**. The button offers the JSON files of PERD's file manager, and the operations read the chosen one themselves. A file is a list of records with the names of the columns above, such as `[{"time_s": 60, "drawdown_m": 0.021}, ...]`. `python tools/to_json.py table.csv` turns a CSV file into one. In a call from Python, pass a connected file as `data`, or CSV text as `table`.

## Results

The bundled example holds the drawdown every minute for two hours at 15 m from a well that pumps 0.5 L/s, computed with $T$ = 8e-4 m²/s and $S$ = 2e-6 and rounded to four digits.

- **Reproduction.** The original `ES_MDA.py`, run unchanged with its default settings after `np.random.seed(0)`, ends with a mean of $T$ = 7.9882e-4 m²/s and $S$ = 2.0287e-6. The port gives $T$ = 7.9878e-4 and $S$ = 2.0298e-6 with the same seed. With the rounding of the original's text files emulated, the port matches the original to all printed digits. Seeds 1 and 2 agree in the same way.
- **Held-out forecast.** With the first 60 minutes for the calibration and the last 60 minutes unseen, ES-MDA gives $T$ between 7.982e-4 and 8.004e-4 m²/s and $S$ between 1.993e-6 and 2.040e-6 over seeds 0 to 4, and a held-out RMSE between 0.03 and 0.11 mm.
- **Benchmark.** The Cooper-Jacob straight line on the same 60 minutes gives $T$ = 8.003e-4, $S$ = 1.998e-6 and a held-out RMSE of 0.11 mm. A least-squares fit of the Theis curve reaches 0.03 mm. The prior mean, without calibration, misses by 62 to 277 mm.
- **Noisy data.** With 5 mm of added noise and an observation error of 5 mm, all three methods reach a held-out RMSE of 4.2 mm, the level of the noise, and the 10 to 90 % band of ES-MDA holds 83 to 85 % of the held-out drawdowns.

ES-MDA therefore does not beat the simple straight-line method on this easy two-parameter problem. Its gains are the uncertainty band, a prior that keeps the estimates plausible when few observations exist, and a generic form that extends to models with many parameters. The original paper shows those larger cases with river and groundwater models that need external executables, which this workflow leaves out.

## Data and licence

The bundled observations are the synthetic example files of the genES-MDA repository. No separate terms are stated for them, and they fall under the MIT licence of the repository. The original code, examples and licence stay in their folders, and the original README is in `docs/UPSTREAM_README.txt`. The workflow never runs the Windows executables of the other examples.

## Run time

A calibration of the bundled example takes about 0.01 s after the first call, and the workflow runs on the `small` compute class.
