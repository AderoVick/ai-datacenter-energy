# Same work, less carbon

**Stochastic control of AI training jobs and accelerator power caps, and how to verify the savings.**
Working paper and open-source toolkit by Victor Odhiambo Adero.

[![tests](https://github.com/AderoVick/ai-datacenter-energy/actions/workflows/tests.yml/badge.svg)](https://github.com/AderoVick/ai-datacenter-energy/actions/workflows/tests.yml)

* **Website and live demo:** <https://aderovick.github.io/ai-datacenter-energy/>
* **Paper:** [HTML](https://aderovick.github.io/ai-datacenter-energy/paper.html) · [PDF](https://aderovick.github.io/ai-datacenter-energy/paper.pdf) · [Markdown](paper/paper.md)
* **Brief for operators, grid partners and investors:** <https://aderovick.github.io/ai-datacenter-energy/brief.html>

Many AI training jobs can wait a few hours, and an accelerator under a power cap does most of its work for much less energy. The grid's marginal emissions and price swing from hour to hour. This repository asks two questions, in a simulation where the truth is known:

1. **How much can a facility save** in emissions and electricity cost per unit of work by deciding, every hour, which training jobs to run and at what power cap, without missing deadlines? The proposed controller solves a two-stage stochastic linear program over the next 96 hours; its twelve scenarios resample the facility's own recent forecast errors and job arrivals, and share the decision for the coming hour.
2. **How would an operator know?** A facility runs one controller at a time. Six designs for measuring the saving from a single run (before–after, a regression energy baseline, three switchbacks and a randomised pod split) are scored against the true saving, which the simulation gets by running the same month twice.

The facility, the grids and the jobs are simulated. No real operator's or grid's data is used.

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
| Perfect foresight (bound) | −12.7% | −14.8% | 0.00% |

* **Busy cluster:** point-forecast MPC −9.2% with 1.37% of jobs late; the proposed controller −11.2% with 0.00%.
* **Tight deadlines:** point-forecast MPC −9.7%, the proposed controller −9.2%. With spare capacity the stochastic hedge did not pay.
* **Coal at the margin** (cheap hours are dirty): the proposed controller cut emissions by 12.1% and cost by 6.3%; the carbon threshold rule changed cost by +3.0%.
* **Verifying the saving** (true change −12.1% on average): regression energy baseline off by +6.5 points (2% interval coverage), one-day switchback +4.4 (34%), **randomised pod split −0.1 (99%)**.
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
* `dcflex.controllers`: the status quo, a fixed power cap, a carbon threshold rule, deterministic MPC, the proposed stochastic MPC and a perfect-foresight bound; the planning problem is a sparse linear program solved with HiGHS.
* `dcflex.sim`: the hour-by-hour simulation and dispatcher (least slack first, with a deadline guard and throttling at the grid connection), and the month's metrics.
* `dcflex.verify`: the six verification designs and their block-bootstrap intervals.
* `dcflex.study`: one replicate of the study.

## Reproduce

```bash
git clone https://github.com/AderoVick/ai-datacenter-energy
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
```

<!-- runtime:start -->The main study (400 simulated months, each under six controllers, plus the verification designs) took 2.8 hours on 11 worker processes; the carbon-price runs took 45 minutes more.<!-- runtime:end --> The scripts write the replicate-level tables, the summaries and `key_numbers.json` to `results/`, and the figures to `figures/`. The paper, this README's results and the overview and brief pages take every number from those files. Every replicate is seeded by its number, so any one can be rerun on its own with `dcflex.study.run_replicate`. The website's demo replays six of the study's facilities from `results/demo.json` and recomputes their monthly totals from the hourly data in the browser.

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

* The facility, grids and jobs are stylised; the size of the saving depends on how much the grid's marginal intensity varies within the jobs' slack. A real facility should measure its own, with the pod-split design.
* Emissions are counted at the marginal intensity of the grid, which measures the effect of moving load, not the average intensity used in annual inventories.
* Not modelled: moving work between sites, storage, checkpointing costs, hardware ageing and revenue from grid services.

## Cite

```bibtex
@techreport{adero2026dcflex,
  author      = {Adero, Victor Odhiambo},
  title       = {Same work, less carbon: stochastic control of AI training jobs and
                 accelerator power caps, and how to verify the savings},
  institution = {AderoVick working papers},
  year        = {2026},
  url         = {https://aderovick.github.io/ai-datacenter-energy/}
}
```

Code: MIT licence. Text and figures: CC BY 4.0.
