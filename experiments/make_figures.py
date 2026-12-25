"""Figures for the paper and website, from results/ (summarize.py and export_demo.py write them).

    python experiments/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))

from dcflex.study import CONTROLLER_ORDER  # noqa: E402
from dcflex.verify import DESIGNS  # noqa: E402
from dcflex.world import SCENARIOS  # noqa: E402

INK, GREY = "#222222", "#8a8a8a"
# Okabe-Ito colours (colour-blind safe); every controller also has its own marker
STYLE = {
    "asap": ("#8a8a8a", "s", "Status quo"),
    "cap": ("#E69F00", "v", "Fixed 70% power cap"),
    "threshold": ("#56B4E9", "^", "Carbon threshold rule"),
    "mpc": ("#0072B2", "o", "MPC, point forecasts"),
    "smpc": ("#D55E00", "D", "Proposed: stochastic MPC"),
    "oracle": ("#222222", "x", "Perfect foresight"),
}
DSTYLE = {
    "before_after": "Before–after",
    "baseline": "Regression energy\nbaseline",
    "switch_1d": "Switchback,\n1-day blocks",
    "switch_2d": "Switchback, 2-day\nblocks, washout",
    "switch_4d": "Switchback, 4-day\nblocks, washout",
    "pod_split": "Proposed:\ntwo pods",
}
SCEN_SHORT = {"base": "Base: gas grid", "coal": "Coal at the margin", "busy": "Busy cluster", "tight": "Tight deadlines"}
LEVEL_COLOURS = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]   # one hue, light = deep cap, dark = full power
INFER = "#d9d9d9"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "savefig.dpi": 160, "figure.dpi": 100, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    })


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches=None)
    plt.close(fig)


def fig1_week(demo: dict, day0: int = 7, days: int = 7):
    """One week of one world: the grid's marginal intensity and price, and the cluster under the status
    quo and under the proposed controller."""
    w = next(x for x in demo["worlds"] if x["scenario"] == "base" and x["rep"] == 0)
    sl = slice(24 * day0, 24 * (day0 + days))
    h = np.arange(24 * days)
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.4), sharex=True,
                             gridspec_kw={"height_ratios": [1, 0.8, 1.35, 1.35], "hspace": 0.32})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.95, bottom=0.11)
    c = np.array(w["carbon"][sl])
    axes[0].plot(h, c, color=INK, lw=1.4)
    axes[0].set_ylabel("kg CO₂/MWh")
    axes[0].set_title("Marginal carbon intensity of the grid")
    axes[0].set_ylim(0, max(c.max() * 1.1, 100))
    p = np.array(w["price"][sl])
    axes[1].plot(h, p, color="#555555", lw=1.2)
    axes[1].set_ylabel("$/MWh")
    axes[1].set_title("Electricity price")
    axes[1].set_ylim(0, np.max(p) * 1.12)
    inf = np.array(w["infer"][sl])
    for ax, ctrl, title in ((axes[2], "asap", "Status quo at full power"),
                            (axes[3], "smpc", "Stochastic MPC with flexible power caps")):
        g = np.array([w["runs"][ctrl]["gpus"][k][sl] for k in range(4)])
        ax.stackplot(h, inf, *g, colors=[INFER] + LEVEL_COLOURS, linewidth=0)
        k = w["runs"][ctrl]["kpi"]
        ax.set_title(title)
        ax.text(1.0, 1.035, f"over 28 days: {1000 * k['intensity']:.0f} kg CO₂ and \\${k['cost_unit']:.0f} per 1000 "
                            f"accelerator-hours of work", transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5,
                color="#444444")
        ax.set_ylabel("accelerators")
        ax.set_ylim(0, 1000)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[3].set_xticks(np.arange(0, 24 * days + 1, 24))
    axes[3].set_xticklabels([])
    axes[3].set_xticks(np.arange(12, 24 * days, 24), minor=True)
    axes[3].set_xticklabels([f"{day_names[(day0 + i) % 7]} · day {day0 + i + 1}" for i in range(days)], minor=True)
    axes[3].tick_params(axis="x", which="minor", length=0)
    axes[3].set_xlim(0, 24 * days)
    handles = [plt.Rectangle((0, 0), 1, 1, color=INFER)] + [plt.Rectangle((0, 0), 1, 1, color=col)
                                                            for col in LEVEL_COLOURS]
    labels = ["inference (never deferred)", "training at 60% power", "70%", "85%", "100%"]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    save(fig, "fig1_week.png")


def fig2_controllers(sc: pd.DataFrame):
    scen = [s for s in SCENARIOS if s in set(sc.scenario)]
    ctrls = [c for c in CONTROLLER_ORDER if c != "asap"]
    fig, axes = plt.subplots(2, len(scen), figsize=(12, 6.6), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.82, bottom=0.09, wspace=0.12, hspace=0.74)
    y = np.arange(len(ctrls))[::-1]
    for j, s in enumerate(scen):
        q = sc[sc.scenario == s].set_index("controller")
        for i, col in enumerate(("carbon_change", "cost_change")):
            ax = axes[i, j]
            ax.axvline(0, color=GREY, lw=0.8)
            for yy, c in zip(y, ctrls):
                colr, mk, _ = STYLE[c]
                v, se = q.loc[c, col], q.loc[c, col + "_se"]
                ax.errorbar(v, yy, xerr=1.96 * np.nan_to_num(se), fmt=mk, color=colr, ms=7, mew=1.6, capsize=0, lw=1.6)
            ax.set_title(SCEN_SHORT[s], fontsize=10.5)
            ax.set_xlabel("% against the status quo", fontsize=9.5)
            lo = min(sc[col].min(), 0) - 2
            ax.set_xlim(lo, max(sc[col].max(), 0) + 2)
    for ax in axes[:, 0]:
        ax.set_yticks(y)
        ax.set_yticklabels([STYLE[c][2] for c in ctrls])
        ax.tick_params(axis="y", length=0)
    for i, text in enumerate(("Emissions per accelerator-hour of work", "Electricity cost per accelerator-hour of work")):
        box = axes[i, 0].get_position()
        fig.text(0.012, box.y1 + 0.06, text, fontsize=11.5, fontweight="bold", color=INK, va="bottom")
    fig.text(0.012, 0.985, "Change against the status quo over 28 days, by scenario (mean, 95% Monte Carlo interval)",
             ha="left", va="top", fontsize=10.5, color="#444444")
    save(fig, "fig2_controllers.png")


def fig3_verify(ver: pd.DataFrame, sd: pd.DataFrame):
    scen = [s for s in SCENARIOS if s in set(ver.scenario)]
    fig, axes = plt.subplots(1, len(scen), figsize=(12, 5.6), sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.16, right=0.985, top=0.86, bottom=0.12, wspace=0.08)
    y = np.arange(len(DESIGNS))[::-1]
    rng = np.random.default_rng(0)
    for ax, s in zip(axes, scen):
        q = sd[sd.scenario == s].set_index("design")
        ax.axvline(0, color=GREY, lw=0.9)
        for yy, d in zip(y, DESIGNS):
            e = 100 * (ver[(ver.scenario == s) & (ver.design == d)].estimate
                       - ver[(ver.scenario == s) & (ver.design == d)].truth).to_numpy()
            colr = "#D55E00" if d == "pod_split" else "#0072B2"
            ax.scatter(e, yy + rng.uniform(-0.22, 0.22, e.size), s=9, color=colr, alpha=0.45, lw=0)
            ax.plot([np.median(e)] * 2, [yy - 0.32, yy + 0.32], color=INK, lw=2)
            ax.text(1.0, yy, f"{q.loc[d, 'coverage']:.0f}%", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=9.5, color=INK)
        ax.text(1.0, y[0] + 0.62, "coverage", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=9, color="#555555")
        truth = f"{q['truth'].mean():.1f}".replace("-", "\u2212")
        ax.set_title(f"{SCEN_SHORT[s]} (true change {truth}% on average)", fontsize=10.5)
        ax.set_xlabel("estimate minus true change (percentage points)")
        lim = np.nanmax(np.abs(100 * (ver.estimate - ver.truth))) * 1.06
        ax.set_xlim(-lim, lim * 1.18)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([DSTYLE[d] for d in DESIGNS])
    fig.suptitle("What six verification designs would report, against the truth (black bar marks the median, "
                 "percentages show 90% interval coverage)", x=0.012, ha="left", fontsize=11, fontweight="bold")
    save(fig, "fig3_verify.png")


def fig4_carbon_price(cp: pd.DataFrame):
    g = cp.groupby("carbon_price")[["carbon_change", "cost_change"]]
    m, se = g.mean(), g.sem()
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.12)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.plot(m.cost_change, m.carbon_change, color="#D55E00", lw=1.4, zorder=1)
    ax.errorbar(m.cost_change, m.carbon_change, xerr=1.96 * se.cost_change, yerr=1.96 * se.carbon_change,
                fmt="D", color="#D55E00", ms=7, capsize=0, lw=1.2)
    positions = {0: (15, 4, "left"), 25: (18, -2, "left"), 50: (13, 5, "left"),
                 100: (-7, -19, "right"), 200: (0, 18, "center"), 400: (22, -6, "left")}
    for p, r in m.iterrows():
        dx, dy, align = positions.get(p, (12, 6, "left"))
        ax.annotate("$" + str(p) + "/t", (r.cost_change, r.carbon_change), xytext=(dx, dy), ha=align,
                    textcoords="offset points", fontsize=9.5, color=INK)
    ax.scatter([0], [0], marker="s", color=GREY, s=50, zorder=3)
    ax.annotate("status quo", (0, 0), xytext=(-8, -15), textcoords="offset points", fontsize=9.5, color="#555555",
                ha="right")
    ax.set_xlim(right=max(1.0, m.cost_change.max() + 1.5))
    ax.set_xlabel("change in electricity cost per unit of work (%)")
    ax.set_ylabel("change in emissions per unit of work (%)")
    ax.set_title(f"Coal-margin grid: internal carbon price from \\$0 to \\${max(m.index)} per tonne "
                 f"({cp.rep.nunique()} months)", fontsize=10.5)
    save(fig, "fig4_carbon_price.png")


def main():
    style()
    sc = pd.read_csv(RESULTS / "summary_controllers.csv")
    sd = pd.read_csv(RESULTS / "summary_designs.csv")
    ver = pd.read_csv(RESULTS / "raw_verify.csv.gz")
    demo = json.loads((RESULTS / "demo.json").read_text(encoding="utf-8"))
    fig1_week(demo)
    fig2_controllers(sc)
    fig3_verify(ver, sd)
    cp_path = RESULTS / "raw_carbon_price.csv.gz"
    if cp_path.exists():
        fig4_carbon_price(pd.read_csv(cp_path))
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
