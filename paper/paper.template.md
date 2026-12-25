---
title: "{{paper_title}}"
author: "Victor Odhiambo Adero"
date: "{{date_text}}"
doi: "{{doi}}"
---

# {{paper_title}}

**Victor Odhiambo Adero** · Independent statistician  
Working paper · {{date_text}} · Simulation study  
[doi.org/{{doi}}](https://doi.org/{{doi}}) · [Interactive study]({{base_url}}#demo) · [Code and data]({{repo_url}})

## Abstract

A training cluster can reduce its reported emissions by delaying jobs past the measurement window. How much does it save per unit of work actually performed, and can an operator measure the saving from a single deployment? I compare six scheduling policies across {{replicates_total}} simulated 28-day months of a 1,000-accelerator facility. A stochastic model predictive controller chooses hourly training allocations and power caps using twelve scenarios for the next 96 hours. Across {{reps_base}} base months it reduced emissions per unit of useful work by {{ccabs_smpc}} and electricity cost per unit by {{kcabs_smpc}} relative to immediate dispatch. Training work performed within the window changed by {{wd_smpc}}. At 84% load, the point-forecast planner missed {{late_mpc_busy}} of deadlines on average. The stochastic planner missed none in those runs. With tighter deadlines, the point-forecast planner achieved lower emissions per unit. To test verification, I compare six designs against paired full-cluster replays. Random allocation of jobs to two simultaneous half-clusters gave the lowest root mean squared error, {{vrmse_pod_split}} percentage points at base load and {{vrmse_pod_split_busy}} at high load. Its nominal 90% intervals covered {{vcov_pod_split}} and {{vcov_pod_split_busy}} of reference effects. The results identify where a controlled pilot would be informative. Actual savings require measurements on the target hardware and grid.

**Keywords** · AI infrastructure, carbon-aware computing, demand flexibility, power capping, model predictive control, measurement and verification, switchback experiments

## 1. Introduction

Suppose a training job arrives on Tuesday afternoon and must finish by Thursday morning. Its operator could start it immediately, run it more slowly under a power cap or wait for a cleaner hour. Waiting looks attractive if the grid forecast is right and the queue stays short. A burst of new submissions can consume that spare capacity. An operator making this choice repeatedly has to value both electricity and the option to do other work later.

The next problem arises when the operator evaluates the change. A lower electricity bill can reflect cheaper hours, fewer completed jobs or more efficient hardware use. A meter records the schedule the operator chose. It cannot show what the same queue would have cost under a different policy. A regression that uses the new hourly schedule as an input can even adjust away the timing change that produced a saving.

I study these questions together. First I compare immediate dispatch, a fixed power cap, a carbon threshold and three rolling planning policies, holding job submissions, weather and grid conditions fixed within a simulated month. Then I compare estimates an operator could construct from one deployment with the reference effect obtained by replaying that month under both policies. The simulation makes both outcomes observable, a useful feature when assessing measurement designs (Rubin 1974).

The comparisons separate three outcomes that matter to an operator. Emissions and cost per unit describe efficiency. Work completed by day 28 describes throughput. Deadline misses describe service quality. An improvement in one of these measures does not establish an improvement in the other two.

## 2. Related work

**Energy use and power limits.** Strubell, Ganesh and McCallum (2019) and Patterson et al. (2021) document the energy and emissions implications of training large models. Dodge et al. (2022) connect cloud workloads to time-varying electricity data. You, Chung and Chowdhury (2023) study the trade-off between training time and energy under different power limits and batch sizes. Here the power–throughput curve is an explicit modelling assumption. A site considering a pilot would have to measure that curve for its own jobs.

**Scheduling and grid emissions.** Liu et al. (2011) consider geographical allocation, while Wiesner et al. (2021) examine shifting work over time. Radovanović et al. (2023) describe how a production system shapes flexible demand using day-ahead capacity limits. Sukprasert et al. (2024) show why savings depend on constraints and the opportunities available for shifting. This experiment keeps the facility in one place. It uses marginal emissions to value changes in load, following the distinction between marginal and average emissions discussed by Hawkes (2010) and Siler-Evans, Azevedo and Morgan (2012).

**Planning under uncertainty.** Model predictive control implements the first decision of a plan and recomputes it at the next decision time (Rawlings, Mayne and Diehl 2017). In two-stage stochastic programming, possible futures share their first decision but permit different later decisions (Birge and Louveaux 2011). The proposed policy combines these ideas with forecast errors and job arrivals sampled from the simulated facility's history.

**Evaluating a change in policy.** Energy baselines are common in measurement and verification (ASHRAE 2014). A scheduling intervention also changes when the meter sees load. Switchbacks assign policies over time, so unfinished jobs can transmit an earlier treatment into a later block (Bojinov, Simchi-Levi and Zhao 2023). A simultaneous experiment avoids that time comparison but may introduce interference through shared resources (Hudgens and Halloran 2008). I measure the resulting errors directly, including the empirical coverage of intervals obtained by resampling dependent observations in blocks (Künsch 1989).

## 3. The simulated facility and grid

### 3.1 The facility

The facility has $N=1{,}000$ accelerators and a {{p_cap}} kW grid connection. A training accelerator at power cap $u_k \in \{0.60,0.70,0.85,1.00\}$ draws $0.70u_k$ kW. Its share of the rest of the server draws another 0.25 kW. An idle accelerator draws 0.10 kW, so the incremental power of training is $e_k=0.70u_k+0.15$ kW. I assume throughput $f_k=u_k^{0.45}$ relative to operation at full power. At the lowest cap the accelerator completes {{thr_60}} of its full-power work in one hour. This assumed curve is an input to the simulation.

Outdoor temperature $T$ determines the cooling and distribution overhead $o(T)$. Let $a$ be $(16-T)/8$ clipped to the interval $[0,1]$ and let $b$ be $7-0.18(T-18)$ clipped to $[3,7.5]$, with temperature in degrees Celsius. Facility power equals IT power multiplied by

$$1+o(T)=1.06+\frac{a}{25}+\frac{1-a}{b}.$$

This gives free cooling below 8 °C, chiller cooling above 16 °C and a blend in between. The resulting power usage effectiveness ranges from 1.10 to about 1.39.

### 3.2 Work

**Inference** takes priority and runs at full power. Its load averages about 30% of the cluster, peaks in the afternoon and falls at weekends. Demand includes a slow upward trend and persistent noise and is capped at 60% of the cluster.

**Training** submissions follow an hourly Poisson process. The arrival rate doubles from 08:00 to 19:00 on weekdays. I set the mean rate to target combined inference and training demand of 68% of full-power capacity in the base scenario. Training work has a lognormal distribution with median 40 full-power accelerator-hours and log standard deviation 1.1, capped at 1,500 accelerator-hours. A job can use at most 8, 16, 32 or 64 accelerators, with probabilities 0.35, 0.30, 0.20 and 0.15. Its deadline equals its release hour plus its minimum full-power duration rounded up to a whole hour, plus 3, 12, 24, 48 or 72 hours of slack with probabilities 0.15, 0.20, 0.30, 0.20 and 0.15. The tight-deadline scenario multiplies the added slack by 0.4 and rounds it to whole hours.

**Useful work** is the sum of training work performed at full-power equivalent speed and inference accelerator-hours served. Each controller receives the same submissions within a simulated world. Different schedules can leave different backlogs after 28 days. The simulation stops there, so the comparison concerns work performed within the window. It excludes the future energy and cost of completing the outstanding work.

### 3.3 The grid

Demand follows a daily curve with morning, afternoon and evening peaks, a weekend dip, temperature effects and persistent noise. Solar output follows a daylight curve with persistent cloud cover. Wind output follows a persistent process with a logistic transformation. Installed solar and wind capacities equal 45% and 30% of typical peak demand. The residual load used to select the marginal plant equals demand less solar and wind output plus a disturbance representing outages, imports and ramping limits. The disturbance follows a stationary first-order autoregression with persistence 0.7 and standard deviation 0.03 in units of peak demand.

The two merit orders differ in where coal enters the mix. All prices below are in US dollars per MWh before adjustments for fuel prices. All intensities are tonnes of CO₂ per MWh.

* **Gas margin.** Clean baseload supplies up to 42% of peak demand at a price of 2–6 and an intensity of zero. Combined-cycle gas extends to 84% at 45–70 and 0.40. Peaking plant extends to 114% at 120–220 and 0.70.
* **Coal margin.** Clean baseload extends to 36%, followed by coal up to 62% at 25–35 and 0.98. Combined-cycle gas extends to 92% at 50–72 and 0.40. Peaking plant extends to 117% at 120–220 and 0.70. Cheap coal can therefore have higher emissions than more expensive gas.

Above the final band, the scarcity price is 400 and the intensity is 0.75. Price rises linearly within each generation band, with a persistent fuel multiplier for fossil generation. Marginal emissions change smoothly at the band boundaries using logistic transitions with a scale of 0.02 of peak demand. Negative residual load gives a zero price and near-zero marginal emissions. The simulated facility takes these hourly prices and marginal intensities as given.

### 3.4 Forecasts

Each hour the facility receives forecasts of residual demand, temperature and inference load for leads $\ell=0,\ldots,95$. A forecast error is the forecast minus the realised value, expressed in relative terms for inference. The revision component has standard deviation

$$s_\ell=s_{\max}\left(1-\exp[-(\ell+1)/\tau]\right).$$

The pairs $(s_{\max},\tau)$ are $(0.07,16)$ for residual demand, $(2.5,30)$ for temperature and $(0.10,8)$ for relative inference load. The simulator sums independent revisions across issue times. Within each issue, standardised revisions have correlation $0.85$ between adjacent leads. The published residual forecast omits the grid disturbance, so its error equals the revision component minus that disturbance. The total residual error has standard deviation $\sqrt{s_\ell^2+0.03^2}$. The price and emissions forecasts use the merit order at the forecast residual load and hold the current fuel multiplier fixed throughout the horizon.

### 3.5 Scenarios

{{table_scenarios_md}}

Random streams are keyed by seed, replicate and component. For example, a coal-margin run and the corresponding base run use identical jobs, weather, demand and renewable generation. Each world provides 11 days of forecast and arrival history, followed by three days of status-quo operation to initialise the queue. Evaluation spans 28 days from a Monday. The simulator also generates the future inputs needed for the final planning horizons.

## 4. Controllers

The controller requests a continuous allocation of training accelerators at each power level for the current hour. The dispatcher assigns that capacity to jobs. For remaining work $R_j$, parallelism limit $q_j$ and deadline $d_j$, a job's slack at hour $t$ is

$$L_j(t)=d_j-t-R_j/q_j.$$

The dispatcher reserves capacity for actual inference demand. It then gives jobs with less than one hour of slack priority at full power in order of increasing slack, subject to the available accelerators. These assignments count against the controller's request, starting at the highest power level. The dispatcher allocates the remaining plan in the same urgency order, using higher power levels first. If actual facility power would exceed the grid connection, it reduces training allocations starting with the jobs with the most slack. Fractional allocations represent fractions of an accelerator-hour. The simulator charges each hour at its realised price and marginal emissions intensity.

### 4.1 Baselines

* **Status quo.** Request as much work as current parallelism and forecast spare capacity allow at full power.
* **Fixed cap.** Make the same request at 70% power. The common urgency rule can override this cap.
* **Carbon threshold.** Request full-power operation when the current forecast intensity is at or below the 40th percentile of the next 24 hourly forecasts, including this hour. In other hours request capacity for jobs with less than six hours of slack.
* **Perfect foresight.** Supply the rolling planner with the realised grid, weather, inference demand and job arrivals for the next 96 hours. This benchmark still uses the common dispatcher, a finite horizon and a joint cost and carbon objective. A different policy can achieve lower emissions in a given run.

### 4.2 The planning problem

The 96-hour horizon has $P=36$ periods consisting of twelve one-hour, six two-hour and eighteen four-hour intervals. Period $p$ lasts $\Delta_p$ hours and ends at $\tau_p$ hours from now. For scenario $s$ and hour $h$, let $\lambda_{sh}$ denote the price in dollars per MWh, $\gamma_{sh}$ the marginal intensity in tonnes of CO₂ per MWh, and $\kappa$ the internal carbon price, set to {{carbon_price}} dollars per tonne in the main study. Define

$$g_{sh}=(\lambda_{sh}+\kappa\gamma_{sh})(1+o_{sh}),\qquad c_{sp}=\frac{1}{1000}\sum_{h\in p}g_{sh}.$$

Here $c_{sp}$ is the cost in dollars of one additional kW of IT load sustained throughout the period. The sum covers one-hour slots and the divisor converts kWh to MWh. Inference and idle power are fixed given the scenario. The objective charges the incremental training load and credits work performed by the horizon at a terminal value

$$v_s=\min_k(e_k/f_k)\,\frac{1}{96{,}000}\sum_{h=0}^{95}g_{sh}.$$

The planner chooses accelerator allocations $n_{spk}$ and cumulative training work $W_{sp}$, with $W_{s0}=0$. The variables $\sigma_{sp}$ and $\omega_{sp}$ measure shortfalls in mandatory work and excess IT power. For $S$ equally weighted scenarios it minimises

$$\frac{1}{S}\sum_{s=1}^S\left[\sum_{p,k}c_{sp}e_kn_{spk}-v_s W_{sP}+\sum_p\Delta_p(\pi_W\sigma_{sp}+\pi_P\omega_{sp})\right].$$

The constraints for each scenario and period are

$$W_{sp}=W_{s,p-1}+\Delta_p\sum_k f_k n_{spk},\qquad 0\le W_{sp}\le R_{sp},$$

$$\sum_k n_{spk}\le A_{sp},\qquad \sum_k e_kn_{spk}\le\bar P_{sp}+\omega_{sp},$$

$$W_{sp}+\sigma_{sp}\ge M_{sp},\qquad n_{s1k}=n_{11k},\qquad n_{spk},\sigma_{sp},\omega_{sp}\ge0.$$

$R_{sp}$ is the work available from the backlog and arrivals before the end of the period. $A_{sp}$ is the smaller of the minimum hourly capacity free of inference, floored at zero, and the total parallelism of jobs released by the period's start. The power budget $\bar P_{sp}$ is the minimum hourly IT headroom after allowing for cooling, inference and the idle draw of all other accelerators.

For each job in the current backlog or scenario arrivals, let $D_{sj}$ denote hours from now to its deadline and $R_{sj}$ its remaining work or full size on arrival. The mandatory work by the period's end is

$$M_{sp}=\sum_j\max\{0,R_{sj}-q_j\max(0,D_{sj}-\tau_p)\}.$$

The planner charges $\pi_W=5$ dollars per accelerator-hour of shortfall per hour and $\pi_P=5$ dollars per kWh of excess IT power. The dispatcher enforces the physical grid limit. The aggregate work constraints approximate job scheduling and can leave individual deadlines unmet.

All scenarios share the first hour's decision. Later decisions are specific to each scenario. The controller applies only the first allocation and solves again the next hour. With $K=4$ power levels there are $K+S[(P-1)K+3P]$ variables, or {{lp_vars}} with twelve scenarios. The implementation calls HiGHS through SciPy and falls back to the status quo if the solver reports failure.

### 4.3 Point forecasts and resampled scenarios

**Point-forecast MPC** uses a single published forecast and the existing queue. It assumes no new submissions over the horizon.

**Stochastic MPC** draws twelve scenarios. Each draws one of the 168 most recent issue hours with a complete observed 96-hour forecast history. The controller subtracts the historical residual and temperature error paths from the current forecasts and divides forecast inference demand by one plus the historical relative error. It recalculates price and emissions from the resampled residual.

For arrivals, each scenario independently draws $b$ uniformly from one to four. For lead $\ell=1,\ldots,95$ it replays submissions from hour $t+(\ell\bmod 24)-24b$, shifting deadlines by the same amount as releases. This repeats one historical daily pattern at matching hours of the day. Comparisons with point-forecast MPC therefore measure the combined effect of resampling forecast errors and anticipating new submissions.

## 5. Verifying the saving

### 5.1 The target

Let $A$ denote status-quo operation and $B$ stochastic MPC. For the same simulated month, let $C$ be facility emissions at hourly marginal intensities and $U$ useful work performed. The full-cluster target is

$$\Delta=\frac{C^B/U^B}{C^A/U^A}-1.$$

A negative change indicates a reduction. Running the entire simulated month under each controller gives the reference value. The verification designs estimate it from observations available under a single operating arrangement.

### 5.2 Six designs

**Before–after** runs $A$ for 14 days and $B$ for the next 14. **Three switchbacks** assign controllers to blocks of one, two or four days. The assignments are randomly permuted with equal counts in the one- and two-day designs. For seven four-day blocks, a fair draw assigns the extra block. Adjacent blocks may use the same controller. The three designs discard the first zero, one or two days of each block, respectively, to limit carryover.

These four time comparisons adjust for day-to-day shifts in grid intensity. For retained days $\mathcal D_g$ assigned to arm $g$, let $\bar\gamma_d$ be the unweighted mean of hourly marginal intensities on day $d$. Each arm uses a ratio of sums,

$$Q_g=\frac{\sum_{d\in\mathcal D_g}C_d}{\sum_{d\in\mathcal D_g}U_d\bar\gamma_d},\qquad \widehat\Delta=Q_B/Q_A-1.$$

**Regression energy baseline** uses the before–after run. I fit hourly facility energy by least squares in the first half, using an intercept, training work, inference, positive degrees above 16 °C and interactions of this temperature term with each workload. I predict energy for the second half using that half's observed work and weather. The estimate is the ratio of actual to predicted emissions minus one, using the same hourly marginal intensities for both totals.

**Randomised pod split** assigns each training job independently with equal probability to one of two 500-accelerator pods. Each receives half the inference demand and half the grid connection. One runs $A$ and the other $B$ throughout evaluation. The estimate compares their emissions per unit of useful work directly.

The nominal 90% intervals use the 5th and 95th bootstrap percentiles. Before–after and regression resample three-day moving blocks separately within each half. The regression is refitted on each resample. Switchbacks resample whole retained blocks within each arm. The pods resample the same four-day moving blocks jointly (Künsch 1989). I use 400 resamples for regression and 1,000 for each other design.

### 5.3 Sources of error

Before–after compares different weeks. Grid adjustment can leave differences in weather, workloads and the timing of clean hours. Switchbacks also inherit unfinished jobs from previous blocks (Bojinov, Simchi-Levi and Zhao 2023). Block duration and discarded days change together here, so their separate effects cannot be identified. The regression conditions on the new controller's hourly work schedule and can miss savings from moving work across hours. The pod split compares simultaneous operations but measures performance at half scale. Shared cooling or a joint power limit could introduce interference in a real facility (Hudgens and Halloran 2008).

## 6. Study design

{{reps_design_text}} Every simulated month is evaluated under all six controllers. The six verification designs are evaluated in the base and busy scenarios. The main simulations, including verification, took {{hours}} hours on {{workers}} workers. A separate sensitivity analysis uses the first {{cp_reps}} coal-margin replicates at internal carbon prices of 0, 25, 50, 100, 200 and 400 dollars per tonne. Reported electricity costs exclude this internal charge.

For each replicate I calculate percentage changes in emissions, electricity cost and energy per unit of useful work relative to its own status quo. I report means across replicates within each scenario. Monte Carlo standard errors use the sample standard deviation of the paired changes divided by the square root of the replicate count. The benchmark comparison is the median across replicates of the ratio of a controller's emissions-intensity reduction to the perfect-foresight reduction. This ratio can exceed 100%.

The late-job measure is the fraction of training jobs due during the evaluation window that finish after their deadlines or remain unfinished at the end. I average these fractions across replicates. Verification error is $100(\widehat\Delta-\Delta)$ in percentage points. Positive bias indicates an underestimate of the saving when the true change is negative. Coverage is the fraction of intervals containing the corresponding full-cluster reference value.

## 7. Results

### 7.1 Efficiency and throughput in the base scenario

The stochastic controller reduced emissions per unit of useful work by {{ccabs_smpc}} and the electricity bill per unit by {{kcabs_smpc}}. Across the {{reps_base}} base months, the 10th and 90th percentiles of the emissions change were {{ccp10_smpc}} and {{ccp90_smpc}}. This range describes variation between simulated months. The smaller standard errors in Table 2 describe uncertainty in the estimated mean.

{{table_ctrl_base_md}}

A fixed power cap reduced energy per unit by {{ecabs_cap}} and emissions per unit by {{ccabs_cap}}. The threshold rule changed energy per unit by {{ec_threshold}} while reducing emissions per unit by {{ccabs_threshold}}. This distinction matters. A policy can move consumption to cleaner hours with very little change in the number of kilowatt-hours used. The stochastic controller combined both approaches and performed {{capped_smpc}} of training work below full power.

![The hourly grid signals and allocation of accelerator time in week two of the first base month.](../figures/fig1_week.png)

*Figure 1. The same arrivals under immediate dispatch and stochastic control. The two upper panels show marginal emissions and electricity price. The lower panels separate inference from training at each power level. The labels above those panels refer to the full month.*

Every policy received the same submissions. Under stochastic control the change in training work performed within 28 days was {{wd_smpc}}, and the change in useful work including inference was {{uc_smpc}}. Some work remained in the queue when measurement stopped. Neither this policy nor immediate dispatch missed any deadlines due in these base months. A job due after the final hour can remain unfinished without counting as a miss. The study does not follow the queue to completion.

### 7.2 Where anticipation helped

{{table_ctrl_scen_md}}

Averaging over the four scenarios would hide a reversal. At base load, the difference between stochastic and point-forecast MPC in emissions change was {{diff_smpc}} percentage points (paired Monte Carlo standard error {{diffse_smpc}}). On the busy cluster it was {{diff_smpc_busy}} points ({{diffse_smpc_busy}}). A negative difference favours the stochastic policy. The policies differ in their treatment of future job arrivals as well as forecast errors, so these differences describe the combined policy change.

At high load, point-forecast MPC missed at least one deadline in {{late_n_mpc_busy}} of {{reps_busy}} months, with a mean late share of {{late_mpc_busy}} and a worst-month share of {{latemax_mpc_busy}}. Stochastic MPC missed none. Its in-window training work changed by {{wd_smpc_busy}} relative to immediate dispatch. These findings make backlog measurement particularly important on a busy cluster.

![Changes in emissions and cost for five alternatives to immediate operation in four scenarios.](../figures/fig2_controllers.png)

*Figure 2. Changes per unit of useful work compared with immediate dispatch. The horizontal lines show approximate 95% Monte Carlo intervals for the means. Each interval extends 1.96 standard errors in either direction.*

With less slack, point-forecast MPC reduced emissions per unit by {{ccabs_mpc_tight}}, compared with {{ccabs_smpc_tight}} under stochastic MPC. Their paired difference was {{diff_smpc_tight}} points ({{diffse_smpc_tight}}). The point policy missed deadlines in {{late_n_mpc_tight}} of {{reps_tight}} months in this scenario and {{late_n_mpc_coal}} of {{reps_coal}} coal-margin months. Small nonzero rates in Table 3 appear as less than 0.01%. None of the {{replicates_total}} stochastic-policy runs recorded a late job. This observation cannot establish a zero risk of delay in deployment.

The perfect-forecast policy plans over a finite horizon and also values electricity cost. In {{beats_oracle}} of the {{reps_base}} base months, stochastic MPC achieved a lower emissions intensity than that benchmark. The median ratio of emissions reductions in Table 2 describes a comparison between two policies. It need not lie between zero and 100%.

### 7.3 The price of shifting consumption

On the coal-margin grid the threshold rule reduced emissions per unit by {{ccabs_threshold_coal}} but changed electricity cost per unit by {{kc_threshold_coal}}. Stochastic MPC reduced emissions by {{ccabs_smpc_coal}} and cost by {{kcabs_smpc_coal}} per unit. Its emissions change relative to point-forecast MPC was {{diff_smpc_coal}} percentage points ({{diffse_smpc_coal}}).

{{table_cp_md}}

In the sensitivity sample, a controller selecting on cost alone changed emissions by {{cp_cc_0}} and cost by {{cp_kc_0}}. At 100 dollars per tonne the corresponding changes were {{cp_cc_100}} and {{cp_kc_100}}. At 400 dollars they were {{cp_cc_400}} and {{cp_kc_400}}. Each pair compares the same {{cp_reps}} months with immediate dispatch. Table 3 uses all {{reps_coal}} coal-margin months, which explains why the estimates at 100 dollars may differ slightly.

Most of the emissions benefit appeared by 100 dollars per tonne. Raising the price from 0 to 100 dollars shifted emissions per unit by {{cp_delta_cc_100}} percentage points (SE {{cp_se_cc_100}}) and electricity cost per unit by {{cp_delta_kc_100}} points (SE {{cp_se_kc_100}}). A further increase to 400 dollars yielded a smaller emissions change of {{cp_delta_cc_400}} points (SE {{cp_se_cc_400}}) while eroding the cost saving by {{cp_loss_400}} points (SE {{cp_se_kc_400}}). Each contrast pairs the same months and uses immediate dispatch as the common denominator.

![Changes in emissions and electricity cost on the coal-margin grid at six different internal carbon prices.](../figures/fig4_carbon_price.png)

*Figure 3. Each point represents one price used by the scheduler. The axes show mean changes per unit of useful work. The bars represent approximate 95% Monte Carlo intervals on each axis. The internal carbon charge affects scheduling decisions and is excluded from electricity expenditure.*

### 7.4 Which verification designs recovered the saving?

{{table_verify_md}}

The pod split had the lowest root mean squared error in both scenarios. In base months its signed mean error was {{vb2_pod_split}} percentage points and its mean absolute error was {{vmae2_pod_split}} points. At high load those values were {{vb2_pod_split_busy}} and {{vmae2_pod_split_busy}}. An average close to zero can conceal errors in opposite directions. The absolute and squared errors show that the small bias here also came with a comparatively narrow spread.

The pod intervals contained the full-cluster effect in {{vcov_pod_split}} of base months and {{vcov_pod_split_busy}} of busy months. The {{vcov_pod_split}} figure indicates conservative intervals in this sample. At base load the regression intervals averaged only {{vwid_baseline}} points wide and covered {{vcov_baseline}} of effects. The baseline estimated a mean change of {{vest_baseline}} where the reference was {{vtruth}}. Conditioning on the observed timing of training leaves the regression little opportunity to recover the effect of moving work.

![Signed errors for each of the six verification designs in the base and busy cases.](../figures/fig3_verify.png)

*Figure 4. Each dot shows one estimated change minus the full-cluster reference in percentage points. A positive value means the design understated the saving. The black bar marks the median. The percentage at right gives empirical coverage of the nominal 90% interval.*

The two-day switchback with a one-day washout had the lowest root mean squared error among the switchbacks in both settings. Its intervals covered {{vcov_switch_2d}} of effects at base load and {{vcov_switch_2d_busy}} when busy. All six designs recovered the direction of the change in the simulated verification months. Their ability to measure its size varied substantially.

### 7.5 Computing time

In the base scenario, simulating one month took an average of {{secs_mpc}} seconds for point-forecast MPC and {{secs_smpc}} seconds for stochastic MPC. The latter corresponds to {{per_solve_smpc}} seconds per controlled hour, including simulation overhead and the initial warm-up. These timings reflect concurrent work on the study machine. They do not isolate solver latency or measure the electricity consumed by the optimiser.

## 8. Discussion and limitations

**Finite measurement windows.** A scheduler can change which jobs appear in a given month's totals. The intensity denominator counts training work performed plus inference served. It treats these as comparable accelerator-hours and gives no extra weight to the completion of a whole job. A field trial should follow the final cohort to completion and report both starting and ending queues. A fixed-work comparison would then include the energy required to drain the queue.

**How to interpret the emissions estimates.** The simulator multiplies the facility's hourly energy by an exogenous marginal emissions rate. These rates represent assumptions about the generator responding to a change in load. A large campus could itself affect the marginal generator, price or network constraints. The calculations cannot establish a change in a real grid's total emissions or serve as an annual emissions inventory.

**What the simulation leaves out.** The model assumes a common power–throughput curve, divisible accelerator time, and no cost for pausing and resuming jobs. Hardware heterogeneity, communication bottlenecks and checkpoint overhead could all change the ordering of policies. The two grids and four scenarios are controlled comparisons with matched seeds. They do not constitute a random sample of data centres.

**Scale and statistical uncertainty.** Each pod operates at half scale. Separate power budgets and shared weather simplify the comparison. A shared cooling system, unequal hardware or a binding campus limit could cause one pod to affect the other. The intervals describe uncertainty under the chosen resampling scheme. Empirical coverage is estimated from only {{verified_base}} months per verification scenario. Uncertainty about the design of the simulator is outside those intervals.

## 9. Implications for a pilot

1. **Measure the queue before changing the scheduler.** Record release times, deadlines, work completed, remaining work and the effect of power limits on each job class. Include jobs spanning the end of a billing period.
2. **Replay the site trace.** Compare immediate dispatch and both planning policies on the same workload. Reconstruct the grid forecasts that were available at each decision time. Pay particular attention to high utilisation and short deadlines.
3. **Test the measurement design.** Where comparable capacity is available, randomise jobs between two simultaneous pods. Monitor shared constraints, check balance, and report uncertainty as well as the mean saving. If only time blocks are feasible, examine sensitivity to the block and washout lengths.
4. **Report the trade-offs.** Set service targets first. Report total and per-unit energy, emissions and cost alongside throughput, backlog and late jobs.

## 10. Reproducibility

The accompanying archive contains the Python package *dcflex*, the raw controller and verification records, the separate carbon-price runs, summary tables and scripts that generate this paper and the interactive replay. The README gives the reproduction commands. The file *results/run_meta.json* records the environment and elapsed time of the main study. The simulation identifies a month by its scenario and replicate number. The demonstration replays base replicates 0–2 and replicate 0 from each of the remaining scenarios.

The software is available under the MIT licence. The manuscript and figures use the Creative Commons Attribution 4.0 licence. All workloads, grid conditions and outcomes are simulated.

## References

ASHRAE (2014). *Guideline 14-2014: Measurement of Energy, Demand, and Water Savings.* Atlanta: ASHRAE.

Birge, J. R. and Louveaux, F. (2011). *Introduction to Stochastic Programming*, 2nd ed. New York: Springer.

Bojinov, I., Simchi-Levi, D. and Zhao, J. (2023). [Design and analysis of switchback experiments](https://arxiv.org/abs/2009.00148). *Management Science* 69(7), 3759–3777.

Dodge, J. et al. (2022). [Measuring the carbon intensity of AI in cloud instances](https://arxiv.org/abs/2206.05229). *Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency (FAccT)*.

Hawkes, A. D. (2010). Estimating marginal CO₂ emissions rates for national electricity systems. *Energy Policy* 38(10), 5977–5987.

Hudgens, M. G. and Halloran, M. E. (2008). Toward causal inference with interference. *Journal of the American Statistical Association* 103(482), 832–842.

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3), 1217–1241.

Liu, Z., Lin, M., Wierman, A., Low, S. H. and Andrew, L. L. H. (2011). Greening geographical load balancing. *Proceedings of ACM SIGMETRICS 2011*.

Patterson, D. et al. (2021). [Carbon emissions and large neural network training](https://arxiv.org/abs/2104.10350). arXiv:2104.10350.

Radovanović, A. et al. (2023). [Carbon-aware computing for datacenters](https://doi.org/10.1109/TPWRS.2022.3173250). *IEEE Transactions on Power Systems* 38(2), 1270–1280.

Rawlings, J. B., Mayne, D. Q. and Diehl, M. M. (2017). *Model Predictive Control: Theory, Computation, and Design*, 2nd ed. Madison: Nob Hill Publishing.

Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology* 66(5), 688–701.

Siler-Evans, K., Azevedo, I. L. and Morgan, M. G. (2012). Marginal emissions factors for the U.S. electricity system. *Environmental Science & Technology* 46(9), 4742–4748.

Strubell, E., Ganesh, A. and McCallum, A. (2019). Energy and policy considerations for deep learning in NLP. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 3645–3650.

Sukprasert, T., Souza, A., Bashir, N., Irwin, D. and Shenoy, P. (2024). [On the limitations of carbon-aware temporal and spatial workload shifting in the cloud](https://noman-bashir.github.io/assets/pdf/EuroSys-2024-Limitations.pdf). *Proceedings of the Nineteenth European Conference on Computer Systems (EuroSys '24)*.

Wiesner, P., Behnke, I., Scheinert, D., Gontarska, K. and Thamsen, L. (2021). [Let's wait awhile: how temporal workload shifting can reduce carbon emissions in the cloud](https://arxiv.org/abs/2110.13234). *Proceedings of the 22nd International Middleware Conference (Middleware '21)*.

You, J., Chung, J.-W. and Chowdhury, M. (2023). [Zeus: understanding and optimizing GPU energy consumption of DNN training](https://www.usenix.org/conference/nsdi23/presentation/you). *20th USENIX Symposium on Networked Systems Design and Implementation (NSDI '23)*.
