---
title: "Same work, less carbon: stochastic control of AI training jobs and accelerator power caps, and how to verify the savings"
author: "Victor Odhiambo Adero"
date: "{{date_text}}"
---

# Same work, less carbon: stochastic control of AI training jobs and accelerator power caps, and how to verify the savings

**Victor Odhiambo Adero** · independent statistician, Nanyuki, Kenya · working paper, {{date_text}}

Website, live demo and code: <{{base_url}}> · <{{repo_url}}>

## Abstract

AI training jobs can often wait a few hours, and accelerators run under a power cap do most of their work for less energy; the grid's marginal emissions and price swing from hour to hour. This paper asks how much an AI compute facility can cut the emissions and electricity cost of a fixed amount of work by choosing, every hour, which jobs to run and at what power, and how an operator could verify such a saving from its own operation. I simulate a 1,000-accelerator facility with deadline-bound training jobs, inference that is never deferred, weather-dependent cooling and a hard grid connection limit, on a gas-margin and a coal-margin grid with forecast errors that grow with lead time. The proposed controller solves, every hour, a two-stage stochastic linear program over the next 96 hours, whose twelve scenarios resample the facility's own recent forecast errors and job arrivals and share the decision for the coming hour. Across {{replicates_total}} simulated 28-day months, each run under six controllers on identical jobs, weather and grid, it cut emissions per accelerator-hour of useful work by {{ccabs_smpc}} and electricity cost by {{kcabs_smpc}} in the base scenario, {{oshare_smpc}} of the perfect-foresight saving, and no job finished late in any of the {{replicates_total}} months. A deterministic controller on point forecasts did as well in the base scenario and slightly better with tight deadlines, but in a busy cluster it saved less ({{ccabs_mpc_busy}} against {{ccabs_smpc_busy}}) and left {{late_mpc_busy}} of jobs late. I then compare six designs for measuring the saving from a single run. A regression energy baseline of the kind used to verify efficiency projects was off by {{vb_baseline}} percentage points on average, and day-by-day switchbacks by {{vb_switch_1d}}; a randomised split of the cluster into two pods was off by {{vb_pod_split}}, and its 90% intervals contained the true saving in {{vcov_pod_split}} of facilities ({{vcov_pod_split_busy}} in the busy cluster). Carbon-aware control of AI training is worth doing and can be verified, but not with the tools built for buildings.

**Keywords:** data centres; AI compute; carbon-aware computing; demand flexibility; power capping; model predictive control; stochastic programming; marginal emissions; measurement and verification; switchback experiments; interference.

## 1. Introduction

Training large machine-learning models is now a material source of electricity demand and emissions (Strubell, Ganesh and McCallum 2019; Patterson et al. 2021), and much of that training is flexible in a way that most electricity demand is not. A job submitted on Tuesday afternoon with a deadline on Thursday morning can run tonight, when the wind blows, or tomorrow at noon, when solar output is high, without anyone noticing; and an accelerator run under a power cap completes most of its work for a disproportionately smaller share of its power (You, Chung and Chowdhury 2023). Meanwhile the carbon intensity of the marginal megawatt-hour on most grids swings by a factor of several within a day (Hawkes 2010; Siler-Evans, Azevedo and Morgan 2012). The combination invites a controller that decides, hour by hour, when each job runs and how hard the accelerators work.

Carbon-aware scheduling of this kind has been studied for cloud workloads (Liu et al. 2011; Wiesner et al. 2021; Radovanović et al. 2023; Sukprasert et al. 2024), and measurement of the carbon intensity of AI is now routine (Dodge et al. 2022). Two questions remain open for a facility dedicated to AI. The first is control under uncertainty: the grid's emissions, the weather that drives cooling, and the stream of new jobs are all forecasts, and a controller that trusts a point forecast may defer work into hours that turn out dirty or into a deadline it cannot meet. The second is verification. A facility runs one controller at a time; what the old controller would have emitted in the same month is never observed. Claims of savings will be made to buyers of clean electricity, lenders and regulators, and the tools for checking them were built for buildings, where an intervention changes how much energy is used, not when.

This paper contributes on both fronts, in a simulation in which the truth is known.

1. **A stochastic model predictive controller for job timing and power caps.** Every hour it solves a two-stage stochastic linear program over the next 96 hours. Its scenarios are built from the facility's own data: past forecast-error paths, added to the current forecast, and past days' job submissions, aligned by hour of day. The scenarios must agree on the decision for the coming hour, which is the one implemented (Birge and Louveaux 2011; Rawlings, Mayne and Diehl 2017). The problem has a few thousand variables and solves in a fraction of a second.
2. **A testbed with a known counterfactual.** A simulated 1,000-accelerator facility on two simulated grids, with forecast errors that grow with lead time and an hour-to-hour surprise no forecast can see. Every simulated month is run under every controller on the same jobs, weather and grid.
3. **A comparison of verification designs.** Before–after, a regression energy baseline in the style of ASHRAE Guideline 14, three switchback designs (Bojinov, Simchi-Levi and Zhao 2023), and a randomised pod split, each scored on its bias and the coverage of its interval against the true saving.

The facility, grids and jobs are simulated; no real operator's or grid's data is used. Section 2 reviews related work, Section 3 describes the simulation, Section 4 the controllers, Section 5 the verification designs and Section 6 the study. Section 7 gives the results, Section 8 discusses limitations and Section 9 makes recommendations.

## 2. Related work

**The energy and carbon of AI.** Strubell, Ganesh and McCallum (2019) estimated the energy and emissions of training natural-language models; Patterson et al. (2021) showed that the choice of data centre, hardware and timing changes the emissions of the same training run by large factors; Dodge et al. (2022) measured the carbon intensity of AI workloads in cloud instances with time-varying grid data and evaluated pausing and shifting jobs. You, Chung and Chowdhury (2023) showed that GPU power limits trade a small loss of training speed for a large cut in energy. This paper takes the power–throughput trade-off as a model input, $w = u^{\alpha}$ for a cap $u$, and asks how to exploit it jointly with timing.

**Carbon-aware and cost-aware scheduling.** Liu et al. (2011) moved load between data centres to follow renewable supply; Wiesner et al. (2021) quantified how much temporal shifting of delay-tolerant jobs can cut emissions; Radovanović et al. (2023) described a production system that shapes a fleet's flexible load day-ahead with virtual capacity curves; Sukprasert et al. (2024) analysed the limits of temporal and spatial shifting and found that much of the benefit comes from simple policies. Most of this work schedules on point forecasts or perfect knowledge. Here the uncertainty in the grid, the weather and the job stream is modelled explicitly, and the value of doing so is measured against a point-forecast controller and against perfect foresight.

**Stochastic model predictive control.** Re-solving an optimisation over a receding horizon and applying the first decision is the core of model predictive control (Rawlings, Mayne and Diehl 2017). When forecasts are uncertain, a two-stage stochastic program shares the first-stage decision across scenarios and lets later decisions adapt (Birge and Louveaux 2011). The scenarios here are resampled from the controller's own forecast-error history, a nonparametric choice that needs no model of the error distribution.

**Measurement and verification.** Energy-savings verification in buildings compares measured energy with a baseline model, typically a regression on weather and activity fitted before the intervention (ASHRAE Guideline 14-2014). Experimental alternatives come from causal inference: the potential-outcomes framework (Rubin 1974), switchback designs that alternate treatments over time and must contend with carryover (Bojinov, Simchi-Levi and Zhao 2023), and the theory of interference between units (Hudgens and Halloran 2008). Block bootstrap methods give intervals for dependent data (Künsch 1989). The contribution here is a head-to-head comparison of these designs for a controller whose effect is to move load in time, with the truth known.

## 3. The simulated facility and grid

### 3.1 The facility

The facility has $N = 1{,}000$ accelerators. A busy accelerator at power cap $u_k \in \{0.60, 0.70, 0.85, 1.00\}$ draws $0.70\,u_k$ kW plus 0.25 kW for the rest of its server, and does $f_k = u_k^{\alpha}$ units of work per hour, with $\alpha = 0.45$: at a 60% cap an accelerator does {{thr_60}} of its full-power work. An idle accelerator draws 0.10 kW. IT power is multiplied by $1 + o(T)$, where $o(T)$ is the cooling and distribution overhead at outdoor temperature $T$: free cooling below 8 °C, chillers whose coefficient of performance falls from 7.5 to 3 as the air warms above 16 °C, and a blend in between, so that the power usage effectiveness ranges from about 1.10 to 1.40. The facility's grid connection is {{p_cap}} kW; when the planned load would exceed it, the jobs with the most slack are throttled.

### 3.2 Work

**Inference** occupies about 30% of the accelerators on average, with a daily peak in the afternoon, a weekend dip, slow growth and persistent noise. It is served first and never deferred.

**Training jobs** arrive as a Poisson process whose rate doubles in working hours on weekdays. Job sizes are lognormal (median 40 accelerator-hours at full power, log-standard deviation 1.1, capped at 1,500); each job can use 8, 16, 32 or 64 accelerators at once (probabilities 0.35, 0.30, 0.20, 0.15); its deadline is its release hour plus its minimum run time plus a slack of 3, 12, 24, 48 or 72 hours (probabilities 0.15, 0.20, 0.30, 0.20, 0.15). The arrival rate is set so that inference and training together demand 68% of the accelerators on average in the base scenario. Work is measured in accelerator-hours at full power, and *useful work* is training work plus inference accelerator-hours.

### 3.3 The grid

Grid demand, in shares of its typical peak, follows a daily profile with morning, afternoon and evening peaks, a weekend dip, a response to heat and cold, and persistent noise. Solar output is a clear-sky curve dimmed by persistent cloud (installed capacity 45% of peak demand); wind is a persistent logistic process (30%). The *residual demand* left for dispatchable plant, plus an hour-to-hour surprise (an AR(1) process with standard deviation 0.03 and persistence 0.7, standing for outages, imports and ramping limits) that no published forecast anticipates, sets the marginal plant on a merit order:

* **Gas grid (base):** clean baseload (0 t CO₂/MWh) up to 42% of peak, combined-cycle gas (0.40 t/MWh, &#36;45–70/MWh) up to 84%, peaking plant (0.70 t/MWh, &#36;120–220/MWh) up to 114%, then scarcity (&#36;400/MWh). Cheap hours are clean hours.
* **Coal grid:** clean baseload up to 36%, coal (0.98 t/MWh, &#36;25–35/MWh) up to 62%, combined-cycle gas (0.40, &#36;50–72) up to 92%, peakers up to 117%. At night and on weak-renewable middays the marginal plant is cheap coal; in the evening, dearer but cleaner gas. Cost and carbon disagree.

Transitions between plants are smoothed over 2% of peak demand; when renewables exceed demand the price is zero and the marginal emissions are zero. Fossil fuel prices drift slowly and unpredictably. Emissions are counted at the marginal intensity: the question is what moving load changes.

### 3.4 Forecasts

At the start of every hour the controllers see forecasts of residual demand, outdoor temperature and inference load for the next 96 hours, and compute price and marginal intensity from the forecast residual. Each forecast error is a sum of revisions made at every later issue time, so that successive forecasts of the same hour move towards the truth like a random walk and the error grows with lead time: the standard deviation at lead $l$ is $s_{\max}(1 - e^{-(l+1)/\tau})$, with $(s_{\max}, \tau) = (0.07, 16)$ for residual demand, $(2.5\,°\mathrm{C}, 30)$ for temperature and $(10\%, 8)$ for inference. The residual surprise of Section 3.3 is added to every error. Training jobs are known only once submitted.

### 3.5 Scenarios

{{table_scenarios_md}}

Each world is drawn from independent random streams keyed by (seed, replicate, stream), so the four scenarios share every draw they do not change: replicate $r$ of the coal scenario has the same weather, demand, renewables and jobs as replicate $r$ of the base scenario. Each run has an 11-day history (for forecasts and arrivals), a 3-day warm-up under the status quo, and a 28-day evaluation window starting on a Monday.

## 4. Controllers

Every hour, each controller returns the number of accelerators to run training work at each power level. A common dispatcher then serves inference first, runs every job with less than an hour of slack at full power (a guard common to all controllers), and gives the planned accelerators to the remaining jobs in order of least slack, the most urgent at the highest power. A job's *slack* (laxity) at hour $t$ is $d_j - t - R_j/q_j$, where $d_j$ is its deadline, $R_j$ its remaining work and $q_j$ its parallelism.

### 4.1 Baselines

* **Status quo:** every job runs as soon as it arrives, at full power.
* **Fixed cap:** the same, at a 70% power cap.
* **Carbon threshold rule:** run freely in hours whose forecast marginal intensity is in the cleanest 40% of the coming 24 hours; otherwise run only jobs with less than six hours of slack.
* **Perfect foresight:** the linear program below with the true grid, weather, inference and future jobs over the next 96 hours: a bound on what planning can achieve, not a controller.

### 4.2 The planning problem

Divide the next 96 hours into $P = 36$ periods $p$ of length $\Delta_p$: twelve of one hour, six of two hours and eighteen of four. For scenario $s$, let $c_{sp} = \sum_{h \in p} (\lambda_{sh} + \kappa\,\gamma_{sh})(1 + o_{sh})$ be the period's cost per kWh of IT power, with price $\lambda$, marginal intensity $\gamma$, an internal carbon price $\kappa$ (&#36;{{carbon_price}} per tonne of CO₂) and overhead $o$; let $e_k$ be the power a busy accelerator at level $k$ draws above idle and $f_k$ its throughput. The decision variables are $n_{spk} \ge 0$, accelerators at level $k$ in period $p$, and the cumulative work $W_{sp}$. The problem is

$$\min_{n, W, \sigma, \omega} \frac{1}{S} \sum_{s=1}^{S} \Big[ \sum_{p,k} c_{sp}\, e_k\, n_{spk} \;-\; v_s W_{sP} \;+\; \pi \sum_p \Delta_p (\sigma_{sp} + \omega_{sp}) \Big]$$

subject to, for every scenario $s$ and period $p$,

$$W_{sp} = W_{s,p-1} + \Delta_p \sum_k f_k\, n_{spk}, \qquad \sum_k n_{spk} \le A_{sp}, \qquad \sum_k e_k\, n_{spk} \le \bar{P}_{sp} + \omega_{sp},$$

$$W_{sp} + \sigma_{sp} \ge M_{sp}, \qquad 0 \le W_{sp} \le R_{sp}, \qquad n_{s1k} = n_{1k} \text{ for all } s, \qquad \sigma, \omega \ge 0.$$

Here $A_{sp}$ is the number of accelerators free of inference in the period, and no more than the total parallelism of the jobs released by its start; $\bar{P}_{sp}$ is the IT power left under the grid connection after inference and idle accelerators; $R_{sp}$ is the work released by the period's end. The deadline constraint uses the *mandatory work* $M_{sp} = \sum_j \max\{0,\; R_j - q_j \max(0, d_j - \tau_p)\}$, the work that must be done by the end $\tau_p$ of period $p$ for every job to finish on time at full parallelism, summed over the backlog and the scenario's future jobs. Cumulative constraints keep the problem linear without assigning work to individual jobs; the dispatcher does that. The terminal value $v_s$, the cost of a unit of work at the scenario's mean cost in the most efficient power level, keeps the program from deferring all work beyond the horizon; $\sigma$ and $\omega$ are penalised slacks ($\pi$, &#36;5 per accelerator-hour or kWh per hour) that keep the program feasible when a deadline or the grid connection cannot be met. The last constraint, non-anticipativity, makes all scenarios share the first hour's decision, which is the one implemented; the problem is re-solved every hour.

With $S$ scenarios the program has $K + S[(P-1)K + 3P]$ variables, {{lp_vars}} for $S = 12$, and is solved with the HiGHS solver through SciPy.

### 4.3 Scenarios from the facility's own history

**Model predictive control (MPC)** solves the program with one scenario: the published point forecasts and only the jobs already submitted.

**The proposed stochastic MPC** uses twelve. Scenario $s$ draws an issue hour $t_s$ at random from the past week whose 96-hour forecast has been fully observed, and takes its forecast errors: the residual-demand, temperature and inference error paths are subtracted from the current forecasts, and price and marginal intensity follow from the merit order. It also draws a number of days $b_s \in \{1, \dots, 4\}$ and adds, as future jobs, the jobs that were submitted $b_s$ (or more) days earlier at the same hour of day. The scenarios therefore carry the facility's own forecast skill and job mix, including their dependence across lead times, without a parametric model of either.

## 5. Verifying the saving

### 5.1 The target

The quantity an operator would report is the relative change in emissions per unit of useful work over the month,

$$\Delta = \frac{C^{B} / U^{B}}{C^{A} / U^{A}} - 1,$$

where $C$ is facility emissions at the marginal intensity, $U$ useful work, $A$ the status quo and $B$ the new controller. In the simulation both are known, from two runs of the same world. In a facility only one can run at any moment.

### 5.2 Six designs

* **Before–after:** $A$ for 14 days, then $B$ for 14 days.
* **Regression energy baseline:** on the same run, a regression of hourly facility energy on training work, inference, cooling-degree hours above 16 °C and their interactions, fitted on the first half and used to predict the second; both measured and predicted energy are booked at the hourly marginal intensity. This is how savings of efficiency projects are commonly verified.
* **Switchbacks:** $A$ and $B$ alternate in randomly ordered blocks of one day; of two days, discarding the first day of each block; or of four days, discarding the first two. Discarding days (a washout) is meant to limit carryover: work deferred in one block runs in the next.
* **Pod split (proposed):** the cluster is split into two pods of 500 accelerators with half the grid connection each; every submitted job is assigned to one at random; one pod runs $A$ and the other $B$ for the whole month.

The designs that compare different days divide each day's emissions by the day's useful work times its mean marginal intensity, the adjustment an analyst would make for the grid's day-to-day swings; the pods share their days and need none. Intervals are 90% percentile bootstrap intervals over days: moving blocks of three days within each half (before–after and baseline, with the regression refitted on each resample), whole blocks within each arm (switchbacks), and moving blocks of four days resampled jointly for the two pods (Künsch 1989).

### 5.3 What can go wrong

In the language of causal inference the unit of a switchback is a block of time, and its outcome depends on earlier blocks' treatments (carryover; Bojinov, Simchi-Levi and Zhao 2023): a controller that defers work leaves a backlog that the next block inherits, whichever controller runs it. Before–after compares different weeks, which differ in weather, grid and jobs. A regression baseline models the energy the old controller would have used, but the saving of a carbon-aware controller is mostly in *when* energy is used, which a model of hourly energy given hourly work does not see. The pod split compares the two controllers on the same hours and the same kind of jobs; it assumes the pods do not interfere (no shared queue, cooling or connection limit binding jointly; Hudgens and Halloran 2008), and it measures the effect at half scale.

## 6. Study design

{{reps_design_text}} Every replicate runs all six controllers; in the base and busy scenarios the six verification designs are also run for the proposed controller. The internal carbon price was varied separately on the coal grid, from &#36;0 to &#36;400 per tonne, on {{cp_reps}} replicates. Monte Carlo standard errors of mean changes are reported where they matter; all differences between controllers are paired by replicate. The main study took {{hours}} hours on {{workers}} worker processes, and the carbon-price runs 45 minutes more.

## 7. Results

### 7.1 What each controller saves

{{table_ctrl_base_md}}

Table 2 gives the base scenario and Figure 1 one week of one facility.

![Figure 1. One simulated week of the base scenario: the grid's marginal intensity and price, and the accelerators in use by power level under the status quo and the proposed controller.](../figures/fig1_week.png)

The fixed power cap alone cut emissions per unit of work by {{ccabs_cap}}, entirely through efficiency: energy per unit of work fell by {{ecabs_cap}}. The carbon threshold rule moved work to clean hours and cut emissions by {{ccabs_threshold}}, with energy per unit of work unchanged ({{ec_threshold}}). The two predictive controllers combined both levers and cut emissions by {{ccabs_mpc}} (point forecasts) and {{ccabs_smpc}} (proposed), against {{ccabs_oracle}} with perfect foresight. In this scenario the two were indistinguishable: each captured a median of about {{oshare_smpc}} of the perfect-foresight saving. Electricity cost fell with emissions ({{kc_smpc}}), because on the gas grid cheap hours are clean hours. No controller lost work: a controller that defers work carries some of it past the end of the window, so the proposed controller did {{wcabs_smpc}} less training work inside the 28 days than the status quo (the point-forecast controller {{wcabs_mpc}} less), which is why every comparison is per unit of useful work. No job finished late in the base scenario under any controller. The status quo also ran into the grid connection limit: about {{curt_asap}} accelerator-hours a month were throttled to stay under it, against {{curt_smpc}} under the proposed controller, which plans within the limit.

### 7.2 When uncertainty matters

{{table_ctrl_scen_md}}

Table 3 gives every scenario, and Figure 2 shows the changes with their Monte Carlo intervals.

![Figure 2. Change in emissions and cost per unit of work against the status quo, by controller and scenario.](../figures/fig2_controllers.png)

When the cluster is busy, a controller that plans only for the jobs already submitted defers work into hours that new arrivals will also need. In the busy scenario the point-forecast controller left {{late_mpc_busy}} of jobs late (worst facility: {{latemax_mpc_busy}}) and cut emissions by {{ccabs_mpc_busy}}. The proposed controller, whose scenarios include resampled arrivals, left no job late and cut emissions by {{ccabs_smpc_busy}}: {{oshare_smpc_busy}} of the perfect-foresight saving, against {{oshare_mpc_busy}}. It also saved more on the coal grid ({{ccabs_smpc_coal}} against {{ccabs_mpc_coal}}). With tighter deadlines all controllers saved less, because there is less slack to move, and the point-forecast controller did slightly better ({{cc_mpc_tight}} against {{cc_smpc_tight}}). In a cluster no busier than the base one, the proposed controller's hedge cost a little of the saving and protected little, since late jobs were rare for both controllers. The value of planning on scenarios therefore depends on how full the cluster is.

### 7.3 When cheap power is dirty

On the coal grid, the cheapest hours are often the dirtiest. The threshold rule, which looks only at carbon, cut emissions by {{ccabs_threshold_coal}} but raised the electricity bill by {{kcabs_threshold_coal}}. The proposed controller, with carbon priced at &#36;{{carbon_price}} per tonne in its objective, cut both: emissions by {{ccabs_smpc_coal}} and cost by {{kcabs_smpc_coal}}.

{{table_cp_md}}

Table 4 and Figure 4 show the trade-off as the internal carbon price varies. With no carbon price the controller chased cheap hours, which on this grid are often coal hours: it cut cost by {{cp_kcabs_0}} but emissions by only {{cp_ccabs_0}}, less than the energy it saved ({{cp_ec_0}}), because the work it moved went to dirtier hours. Between &#36;50 and &#36;100 per tonne the emissions cut rose from {{cp_ccabs_50}} to {{cp_ccabs_100}} while the cost saving fell from {{cp_kcabs_50}} to {{cp_kcabs_100}}. Above &#36;100 a higher price bought little: at &#36;400 emissions fell by {{cp_ccabs_400}} and cost by {{cp_kcabs_400}}. At every price the bill was lower than under the status quo (at the higher prices by about the energy the power caps saved), and no job was late. The results at &#36;100 differ slightly from Section 7.2 because only the first {{cp_reps}} replicates were run here.

![Figure 4. The proposed controller on the coal-margin grid at internal carbon prices from zero to 400 dollars per tonne.](../figures/fig4_carbon_price.png)

### 7.4 How to measure the saving

{{table_verify_md}}

Table 5 and Figure 3 compare the designs. The regression energy baseline reported a saving of {{vest_baseline}} on average when the truth was {{vtruth}}. It captured roughly the energy saved by power caps (energy per unit of work fell by {{ecabs_smpc}}) but not the emissions avoided by moving work in time, and its narrow intervals contained the truth in {{vcov_baseline}} of facilities. Before–after remained biased by {{vb_before_after}} points after the grid adjustment, and was noisy (RMSE {{vrmse_before_after}} points; coverage {{vcov_before_after}}). One-day switchbacks were biased towards zero ({{vb_switch_1d}} points), because work deferred on a $B$ day ran on the following $A$ day. The washout cut the bias to {{vb_switch_2d}} with two-day blocks and {{vb_switch_4d}} with four-day blocks, and the RMSE from {{vrmse_switch_1d}} to {{vrmse_switch_2d}} and {{vrmse_switch_4d}}. With fewer usable days, though, their intervals contained the truth in only {{vcov_switch_2d}} and {{vcov_switch_4d}} of facilities. The pod split had a mean error of {{vb_pod_split}} points, an RMSE of {{vrmse_pod_split}} and {{vcov_pod_split}} coverage in the base scenario, and {{vb_pod_split_busy}}, {{vrmse_pod_split_busy}} and {{vcov_pod_split_busy}} in the busy one. Its intervals were, if anything, too wide in the base scenario, yet narrower than those of every design except the regression baseline (average width {{vwid_pod_split}} points, against {{vwid_switch_4d}} for four-day switchbacks).

![Figure 3. Estimated minus true change in emissions per unit of work, by verification design.](../figures/fig3_verify.png)

### 7.5 Computing cost

Simulating a 28-day month took {{secs_mpc}} seconds with the point-forecast controller and {{secs_smpc}} seconds with the proposed one, on one processor core: at most {{per_solve_smpc}} seconds per hourly decision, counting the simulation itself. A facility makes one decision an hour, so either is negligible.

## 8. Discussion and limitations

**A simulation, not a facility.** The grids, the jobs and the hardware are stylised. The saving depends above all on how much the marginal intensity varies within the slack of the jobs; on a grid whose marginal plant rarely changes, there is little to move. The pod split is the means to find out on a real facility.

**Marginal, not average, emissions.** The study counts emissions at the marginal intensity, which measures the consequence of moving load. Annual inventories often use average intensities, under which shifting load changes reported emissions differently. Estimating marginal intensities for a real grid is itself uncertain (Hawkes 2010; Siler-Evans, Azevedo and Morgan 2012).

**Scale and interference.** The pod split estimates the effect on a half-size pod. In the simulation the half-size estimate was close to the full-scale truth (mean error {{vb_pod_split}} points in the base scenario, {{vb_pod_split_busy}} in the busy one); in a real facility, packing and network effects may differ with scale, and pods that share cooling or a connection limit can interfere. A longer split, or a split by time zone of jobs, may be needed.

**What is not modelled.** Moving work between sites, on-site storage, power-hungry checkpointing when jobs are paused, accelerator ageing under power cycling and the operator's revenue from grid services are all left out. Users' tolerance for waiting is taken as given through the deadline; a real deployment needs a way to ask for it.

## 9. Recommendations

1. **Collect a deadline with every job.** Without it, no controller can move work.
2. **Control timing and power together.** In the simulation neither lever alone came close to the combined saving ({{cc_cap}} for the cap, {{cc_threshold}} for the threshold rule, {{cc_smpc}} for the proposed controller).
3. **Plan on scenarios when the cluster is busy.** With spare capacity, point-forecast MPC did as well (slightly better with tight deadlines) for an eighth of the computing; in the busy cluster and on the coal grid the stochastic version saved more and kept every deadline.
4. **Price carbon explicitly where cheap power is dirty**, and choose the price knowing what it buys (Table 4).
5. **Verify with a randomised pod split, reported with a block-bootstrap interval.** Do not verify a carbon-aware controller with an energy regression baseline. If the cluster cannot be split, use switchback blocks of several days with a washout, and expect a bias towards zero of about a point and intervals that are too narrow.

## 10. Reproducibility

The package `dcflex` (MIT licence) contains the simulation, the controllers, the verification designs and the study; the repository holds every result in this paper and the scripts that regenerate each table and figure from them. Every replicate can be rerun on its own from its seed. The website replays six of the study's facilities hour by hour and recomputes their totals in the browser.

## References

ASHRAE (2014). *Guideline 14-2014: Measurement of Energy, Demand, and Water Savings.* Atlanta: ASHRAE.

Birge, J. R. and Louveaux, F. (2011). *Introduction to Stochastic Programming*, 2nd ed. New York: Springer.

Bojinov, I., Simchi-Levi, D. and Zhao, J. (2023). Design and analysis of switchback experiments. *Management Science* 69(7), 3759–3777.

Dodge, J. et al. (2022). Measuring the carbon intensity of AI in cloud instances. *Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency (FAccT)*.

Hawkes, A. D. (2010). Estimating marginal CO₂ emissions rates for national electricity systems. *Energy Policy* 38(10), 5977–5987.

Hudgens, M. G. and Halloran, M. E. (2008). Toward causal inference with interference. *Journal of the American Statistical Association* 103(482), 832–842.

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3), 1217–1241.

Liu, Z., Lin, M., Wierman, A., Low, S. H. and Andrew, L. L. H. (2011). Greening geographical load balancing. *Proceedings of ACM SIGMETRICS 2011*.

Patterson, D. et al. (2021). Carbon emissions and large neural network training. arXiv:2104.10350.

Radovanović, A. et al. (2023). Carbon-aware computing for datacenters. *IEEE Transactions on Power Systems* 38(2), 1270–1280.

Rawlings, J. B., Mayne, D. Q. and Diehl, M. M. (2017). *Model Predictive Control: Theory, Computation, and Design*, 2nd ed. Madison: Nob Hill Publishing.

Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology* 66(5), 688–701.

Siler-Evans, K., Azevedo, I. L. and Morgan, M. G. (2012). Marginal emissions factors for the U.S. electricity system. *Environmental Science & Technology* 46(9), 4742–4748.

Strubell, E., Ganesh, A. and McCallum, A. (2019). Energy and policy considerations for deep learning in NLP. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 3645–3650.

Sukprasert, T., Souza, A., Bashir, N., Irwin, D. and Shenoy, P. (2024). On the limitations of carbon-aware temporal and spatial workload shifting in the cloud. *Proceedings of the Nineteenth European Conference on Computer Systems (EuroSys '24)*.

Wiesner, P., Behnke, I., Scheinert, D., Gontarska, K. and Thamsen, L. (2021). Let's wait awhile: how temporal workload shifting can reduce carbon emissions in the cloud. *Proceedings of the 22nd International Middleware Conference (Middleware '21)*.

You, J., Chung, J.-W. and Chowdhury, M. (2023). Zeus: understanding and optimizing GPU energy consumption of DNN training. *20th USENIX Symposium on Networked Systems Design and Implementation (NSDI '23)*.
