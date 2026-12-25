# Same work, less carbon? Scheduling AI training under uncertainty and verifying emissions savings

Victor Odhiambo Adero · Working paper · 25 December 2026

[Interactive study](https://aderovick.github.io/ai-datacenter-energy/#demo) · [Read the paper](https://aderovick.github.io/ai-datacenter-energy/paper.html) · [PDF](https://aderovick.github.io/ai-datacenter-energy/paper.pdf) · [Operator brief](https://aderovick.github.io/ai-datacenter-energy/brief.html) · [Zenodo](https://zenodo.org/records/25634124) · [DOI 10.5281/zenodo.25634124](https://doi.org/10.5281/zenodo.25634124)

How much can a cluster save by waiting for cleaner electricity? This simulation compares six scheduling policies and six ways to measure their effects. The study covers 400 synthetic months. Jobs with deadlines after day 28 can remain queued, so the results report work completed alongside emissions and cost per unit.

The [source and data archive](https://aderovick.github.io/ai-datacenter-energy/source.zip) includes the simulator, the [paper](paper/paper.md), 2,400 controller runs, 1,200 verification records and 180 carbon-price comparisons. Extract the entire archive before running the commands below.

## Key results

<!-- key-results:start -->
Base scenario (100 simulated 28-day months of a 1,000-accelerator facility on a gas-margin grid), change per accelerator-hour of useful work against running every job at once at full power, on the same jobs, weather and grid:

| Controller | Emissions | Electricity cost | Jobs late |
|---|---:|---:|---:|
| Status quo: every job at once, full power | – | – | 0.00% |
| Fixed 70% power cap | −5.3% | −5.3% | 0.00% |
| Carbon threshold rule | −7.3% | −9.0% | 0.00% |
| Model predictive control, point forecasts | −12.2% | −13.8% | 0.00% |
| **Proposed: stochastic model predictive control** | **−12.1%** | **−14.0%** | **0.00%** |
| Perfect-forecast benchmark | −12.7% | −14.8% | 0.00% |

* **Busy cluster.** Point-forecast MPC changed emissions per unit by −9.2% and missed 1.37% of deadlines due within the month. For stochastic MPC, those figures were −11.2% and 0.00%.
* **Coal at the margin.** The proposed controller cut emissions by 12.1% and cost by 6.3%. The carbon threshold rule changed cost by +3.0%.
* **Verification in base months.** The regression baseline had 6.8 points of root mean squared error. The pod split had 0.6 points with 99% coverage of its nominal 90% interval.
* **Work completed in 28 days.** Training work changed by −0.97% under stochastic control in base months. Jobs with later deadlines could remain unfinished when observation ended.
<!-- key-results:end -->

## What is in the package

```python
from dcflex import SCENARIOS, make_world, metrics, simulate
from dcflex.verify import verify_all

w = make_world(SCENARIOS["base"], rep=0)          # weather, grid, inference, jobs and forecasts, hour by hour
status_quo = metrics(simulate(w, "asap"), w.scen.alpha)
proposed = metrics(simulate(w, "smpc"), w.scen.alpha)
print(proposed["intensity"] / status_quo["intensity"] - 1)   # change in kg CO2 per accelerator-hour of work

est = verify_all(w, "smpc")    # what each verification design would report, with a 90% interval
```

* `dcflex.world`: the facility (1,000 accelerators, four power caps, weather-dependent cooling, a grid connection limit), the grid (demand, solar and wind through a gas or coal merit order that sets price and marginal emissions), inference demand, training jobs with deadlines, and forecasts whose errors grow with lead time.
* `dcflex.controllers`: the status quo, a fixed power cap, a carbon threshold rule, deterministic MPC, the proposed stochastic MPC and a perfect-forecast benchmark; the planning problem is a sparse linear program solved with HiGHS.
* `dcflex.sim`: the hour-by-hour simulation and dispatcher (least slack first, with a deadline guard and throttling at the grid connection), and the month's metrics.
* `dcflex.verify`: the six verification designs and their block-bootstrap intervals.
* `dcflex.study`: one replicate of the study.

## Reproduce

For a quick, independent check of the supplied results, open a terminal in the extracted project folder and run `python experiments/audit.py results --all`. This uses only the Python standard library. The check verifies the complete study, the 30 paired months at each carbon price, and the 36 replays. For a fast rebuild, install dependencies and skip `run_study.py`, `carbon_price.py` and `export_demo.py`. Printing requires Chrome or Edge. The HTML-only build uses `python experiments/build_site.py --no-pdf`.

```bash
cd ai-datacenter-energy
pip install -e ".[test,site]"
pytest                                            # unit tests
python experiments/smoke_test.py                  # the pipeline end to end, a few minutes
python experiments/run_study.py --reps base=100,coal=100,busy=100,tight=100 --verify base,busy --workers 8
#   interrupted? the same command with --resume picks up from the last checkpoint
python experiments/carbon_price.py --reps 30 --workers 8
python experiments/summarize.py
python experiments/export_demo.py --workers 6
python experiments/make_figures.py
python experiments/build_paper.py
python experiments/build_site.py
python experiments/audit.py results --all --assets docs/assets
```

<!-- runtime:start -->The full study (400 simulated months, each under six controllers, plus the verification designs, excluding the separate carbon-price sweep) took 2.8 hours on 11 worker processes.<!-- runtime:end --> The scripts write the replicate-level tables, the summaries and `key_numbers.json` to `results/`, and the figures to `figures/`. The paper, this README's results and the overview and brief pages take every number from those files. Every replicate is seeded by its number, so any one can be rerun on its own with `dcflex.study.run_replicate`. The website's demo replays six of the study's facilities from `results/demo.json` and recomputes their monthly emissions intensity from the hourly data in the browser.

## How to read the results

The raw files use the scenario and replicate number together to identify a simulated month. The summary files use percentages for changes in emissions, electricity cost, energy and work. Negative changes mean a decrease relative to immediate dispatch. In the controller summary, `work_change` measures training alone and `useful_change` includes inference. The raw controller file stores the share of jobs late as a fraction. The summary and carbon-price files express it as a percentage. Only jobs due inside the simulated window enter that measure. The verification summary reports errors and interval widths in percentage points, and coverage in percent. Fields ending in `_se` are Monte Carlo standard errors.

## Repository layout

```
src/dcflex/          the package
tests/               unit tests (pytest)
experiments/         the study, summaries, figures, paper and site builders, smoke test
results/             raw replicate tables, summaries, demo data
figures/             the paper's figures
paper/               paper.template.md (edit this) and paper.md (generated)
site/                templates, page fragments, stylesheet and demo script of the website
docs/                the built website (GitHub Pages)
```

## Scope and limits

* The facility, grids and jobs are synthetic. Savings depend on how much the grid's marginal intensity varies within each job's scheduling window. A real pilot could test the result with a randomised pod split if the two pods can be isolated.
* The model uses marginal emissions to estimate the effect of shifting load. Annual emissions inventories use different accounting conventions.
* The model omits transfers between sites, storage, checkpointing costs, hardware ageing and revenue from grid services.

## Cite

Adero, Victor Odhiambo (2026). *Same work, less carbon? Scheduling AI training under uncertainty and verifying emissions savings*. AderoVick working paper, 25 December. Simulation study. [https://doi.org/10.5281/zenodo.25634124](https://doi.org/10.5281/zenodo.25634124) · [BibTeX](CITATION.bib)

Code is licensed under MIT. The text and figures are licensed under CC BY 4.0. The included MathJax build is distributed under its own licence in site/assets/mathjax-LICENSE.txt.
