"""Fill the paper's numbers from the study's outputs.

    python experiments/build_paper.py

Reads paper/paper.template.md and results/ (summarize.py writes it) and writes paper/paper.md, the
version people read on GitHub and the one build_site.py turns into the web page and PDF, and the
key-results block of README.md. Every number comes through a named placeholder, the same ones the
site uses, so the paper cannot drift from the study. Edit the template, not paper.md.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_site import ROOT, SCEN_SHORT, fill, load, num, pctc, signed, site_values  # noqa: E402

from dcflex.controllers import N_SCEN, PERIODS  # noqa: E402
from dcflex.study import CONTROLLER_ORDER, DESIGN_LABELS  # noqa: E402
from dcflex.verify import DESIGNS  # noqa: E402
from dcflex.world import HORIZON, K, SCENARIOS, WINDOW  # noqa: E402

MD_NAME = {"asap": "Status quo", "cap": "Fixed 70% cap", "threshold": "Carbon threshold rule",
           "mpc": "MPC, point forecasts", "smpc": "**Proposed: stochastic MPC**", "oracle": "Perfect foresight (bound)"}
SCEN_TEXT = {
    "base": ("Base", "Gas-margin grid, cluster 68% loaded, slack of 3 to 72 hours."),
    "coal": ("Coal margin", "As the base, with a coal block between clean baseload and gas: cheap hours are dirty."),
    "busy": ("Busy cluster", "As the base, with 84% of the accelerators in demand on average."),
    "tight": ("Tight deadlines", "As the base, with every job's slack cut to 40%."),
}


def _md_table(header, align, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def table_scenarios(reps: dict, verified: dict) -> str:
    rows = [[SCEN_TEXT[s][0], SCEN_TEXT[s][1], str(reps.get(s, "–")), str(verified.get(s, 0))]
            for s in SCENARIOS if s in reps]
    return ("**Table 1.** Scenarios. Each replicate is a 28-day month of the facility.\n\n"
            + _md_table(["Scenario", "What changes", "Replicates", "With verification"],
                        ["---", "---", "---:", "---:"], rows))


def table_ctrl_base(sc: pd.DataFrame) -> str:
    b = sc[sc.scenario == "base"].set_index("controller")
    rows = []
    for c in CONTROLLER_ORDER:
        r = b.loc[c]
        if c == "asap":
            rows.append([MD_NAME[c], "–", "–", "–", f"{num(r.late_share, 2)}%", f"{num(r.capped_share, 0)}%", "–",
                         num(r.seconds, 0)])
            continue
        rows.append([MD_NAME[c], f"{pctc(r.carbon_change)} ({num(r.carbon_change_se, 2)})",
                     f"{pctc(r.cost_change)} ({num(r.cost_change_se, 2)})", pctc(r.energy_change),
                     f"{num(r.late_share, 2)}%", f"{num(r.capped_share, 0)}%",
                     "–" if c == "oracle" else f"{num(r.oracle_share, 0)}%", num(r.seconds, 0)])
    a = b.loc["asap"]
    cap = (f"**Table 2.** Base scenario, {int(a.reps)} simulated facilities. Mean change against the status quo on the "
           f"same month, per accelerator-hour of useful work (Monte Carlo standard error). Status quo: "
           f"{num(1000 * a.intensity, 0)} kg CO₂ and &#36;{num(a.cost_unit, 0)} per 1000 accelerator-hours, "
           f"{num(a.energy_unit, 3)} kWh per accelerator-hour. Late: share of jobs due in the window that missed their "
           f"deadline. Capped: share of training work done below full power. Captured: median share of the perfect-"
           f"foresight cut in emissions per unit of work. Seconds: compute time to simulate the month.")
    return cap + "\n\n" + _md_table(["Controller", "Emissions", "Cost", "Energy", "Late", "Capped", "Captured", "Seconds"],
                                    ["---"] + ["---:"] * 7, rows)


def table_ctrl_scen(sc: pd.DataFrame) -> str:
    scen = [s for s in SCENARIOS if s in set(sc.scenario)]
    q = sc.set_index(["scenario", "controller"])
    rows = []
    for c in CONTROLLER_ORDER:
        if c == "asap":
            continue
        rows.append([MD_NAME[c]] + [f"{pctc(q.loc[(s, c)].carbon_change)} / {pctc(q.loc[(s, c)].cost_change)} / "
                                    f"{num(q.loc[(s, c)].late_share, 2)}%" for s in scen])
    rows.append(["Status quo, jobs late"] + [f"{num(q.loc[(s, 'asap')].late_share, 2)}%" for s in scen])
    cap = ("**Table 3.** Every scenario: change in emissions / change in cost per unit of work against the status quo / "
           "share of jobs late.")
    return cap + "\n\n" + _md_table(["Controller"] + [SCEN_SHORT[s] for s in scen], ["---"] + ["---:"] * len(scen), rows)


def table_verify(sd: pd.DataFrame) -> str:
    blocks = []
    for s in [s for s in SCENARIOS if s in set(sd.scenario)]:
        q = sd[sd.scenario == s].set_index("design")
        rows = []
        for d in DESIGNS:
            r = q.loc[d]
            name = f"**{DESIGN_LABELS[d]}**" if d == "pod_split" else DESIGN_LABELS[d]
            rows.append([name, pctc(r.estimate), f"{signed(r.bias, 2)} ({num(r.bias_se, 2)})", num(r.rmse, 2),
                         f"{num(r.coverage, 0)}%", num(r.width, 1), f"{num(r.wrong_sign, 0)}%"])
        blocks.append(f"*{SCEN_SHORT[s]} scenario: true change {pctc(q.truth.mean())} on average, "
                      f"{int(q.reps.iloc[0])} facilities.*\n\n"
                      + _md_table(["Design", "Mean estimate", "Mean error (s.e.)", "RMSE", "90% coverage", "Width",
                                   "Wrong sign"], ["---"] + ["---:"] * 6, rows))
    cap = ("**Table 5.** Verification designs: estimated change in emissions per unit of work under the proposed "
           "controller, against the true change from running the same month twice. Errors and widths in percentage "
           "points.")
    return cap + "\n\n" + "\n\n".join(blocks)


def table_cp(cp: pd.DataFrame | None) -> str:
    if cp is None:
        return "*The carbon-price runs have not been made.*"
    g = cp.groupby("carbon_price")
    m, se = g[["carbon_change", "cost_change", "energy_change", "late_share"]].mean(), g[["carbon_change", "cost_change"]].sem()
    rows = [[f"&#36;{int(p)}",f"{pctc(r.carbon_change)} ({num(se.loc[p, 'carbon_change'], 2)})",
             f"{pctc(r.cost_change)} ({num(se.loc[p, 'cost_change'], 2)})", pctc(r.energy_change),
             f"{num(r.late_share, 2)}%"] for p, r in m.iterrows()]
    cap = (f"**Table 4.** The proposed controller on the coal-margin grid with different internal carbon prices, "
           f"{cp.rep.nunique()} facilities: mean change against the status quo (standard error).")
    return cap + "\n\n" + _md_table(["Carbon price per tonne", "Emissions", "Cost", "Energy", "Jobs late"],
                                    ["---:"] * 5, rows)


def paper_values() -> dict:
    v = site_values()
    sc, sd, key, cp, _ = load()
    reps = key["reps"]
    v.update({"table_scenarios_md": table_scenarios(reps, key["verified"]), "table_ctrl_base_md": table_ctrl_base(sc),
              "table_ctrl_scen_md": table_ctrl_scen(sc), "table_verify_md": table_verify(sd), "table_cp_md": table_cp(cp)})
    P = len(PERIODS)
    v["lp_vars"] = f"{K + N_SCEN * ((P - 1) * K + 3 * P):,}"
    smpc = sc[(sc.scenario == "base") & (sc.controller == "smpc")].iloc[0]
    # an upper bound: the 72-hour warm-up runs the status quo, and the time includes the simulation itself
    v["per_solve_smpc"] = num(smpc.seconds / WINDOW, 2)
    v["horizon"] = HORIZON
    v["reps_design_text"] = (f"The study has {sum(reps.values()):,} replicates: "
                             + ", ".join(f"{n} in the {SCEN_SHORT[s].lower()} scenario" for s, n in reps.items())
                             + ", with the same seeds in every scenario.")
    return v


README_RESULTS = """Base scenario ({{reps_base}} simulated 28-day months of a 1,000-accelerator facility on a gas-margin grid), change per accelerator-hour of useful work against running every job at once at full power, on the same jobs, weather and grid:

| Controller | Emissions | Electricity cost | Jobs late |
|---|---:|---:|---:|
| Status quo: every job at once, full power | – | – | {{late_asap}} |
| Fixed 70% power cap | {{cc_cap}} | {{kc_cap}} | {{late_cap}} |
| Carbon threshold rule | {{cc_threshold}} | {{kc_threshold}} | {{late_threshold}} |
| Model predictive control, point forecasts | {{cc_mpc}} | {{kc_mpc}} | {{late_mpc}} |
| **Proposed: stochastic model predictive control** | **{{cc_smpc}}** | **{{kc_smpc}}** | **{{late_smpc}}** |
| Perfect foresight (bound) | {{cc_oracle}} | {{kc_oracle}} | {{late_oracle}} |

* **Busy cluster:** point-forecast MPC {{cc_mpc_busy}} with {{late_mpc_busy}} of jobs late; the proposed controller {{cc_smpc_busy}} with {{late_smpc_busy}}.
* **Tight deadlines:** point-forecast MPC {{cc_mpc_tight}}, the proposed controller {{cc_smpc_tight}}. With spare capacity the stochastic hedge did not pay.
* **Coal at the margin** (cheap hours are dirty): the proposed controller cut emissions by {{ccabs_smpc_coal}} and cost by {{kcabs_smpc_coal}}; the carbon threshold rule changed cost by {{kc_threshold_coal}}.
* **Verifying the saving** (true change {{vtruth}} on average): regression energy baseline off by {{vb_baseline}} points ({{vcov_baseline}} interval coverage), one-day switchback {{vb_switch_1d}} ({{vcov_switch_1d}}), **randomised pod split {{vb_pod_split}} ({{vcov_pod_split}})**."""

README_RUNTIME = ("The main study ({{replicates_total}} simulated months, each under six controllers, plus the "
                  "verification designs) took {{hours}} hours on {{workers}} worker processes; the carbon-price runs "
                  "took 45 minutes more.")


def fill_readme(values: dict) -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    for name, block in (("key-results", README_RESULTS), ("runtime", README_RUNTIME)):
        body = fill(block, values)
        sep = "\n" if name == "key-results" else ""
        pattern = re.compile(rf"(<!-- {name}:start -->).*?(<!-- {name}:end -->)", re.S)
        if not pattern.search(text):
            raise SystemExit(f"README.md is missing the {name} markers")
        text = pattern.sub(lambda m: m.group(1) + sep + body + sep + m.group(2), text, count=1)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    src = (ROOT / "paper" / "paper.template.md").read_text(encoding="utf-8")
    values = paper_values()
    fill_readme(values)
    out = fill(src, values)
    left = re.findall(r"\{\{\w+\}\}|@@\w+@@|\[\[CHECK[^\]]*\]\]", out)
    if left and "--draft" not in sys.argv:
        raise SystemExit(f"unfilled placeholders: {sorted(set(left))}")
    banner = ("<!-- Generated by experiments/build_paper.py from paper/paper.template.md and results/. "
              "Edit the template, not this file. -->\n")
    out = re.sub(r"\A(---\n.*?\n---\n)", lambda m: m.group(1) + banner, out, flags=re.S)
    (ROOT / "paper" / "paper.md").write_text(out, encoding="utf-8", newline="\n")
    print("paper/paper.md written,", len(out.split()), "words", "(draft: markers left)" if left else "")


if __name__ == "__main__":
    main()
