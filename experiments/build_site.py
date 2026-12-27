"""Build the GitHub Pages site in docs/ from the study's outputs.

    python experiments/build_site.py            # site and docs/paper.pdf
    python experiments/build_site.py --no-pdf   # site only

Reads results/ (run_study.py, carbon_price.py, summarize.py and export_demo.py write it), figures/
(make_figures.py), paper/paper.md and the templates in site/, and writes docs/. Every number on the
overview and brief pages is filled in from results/, so they cannot drift from the study. Requires
the optional ``markdown`` package (``pip install -e ".[site]"``). The PDF is printed by
experiments/build_pdf.py with Edge or Chrome.
"""
from __future__ import annotations

import html
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
SITE = ROOT / "site"
BASE_URL = "https://aderovick.github.io/ai-datacenter-energy/"
REPO_URL = "https://github.com/AderoVick/ai-datacenter-energy"
PAPER_DESCRIPTION = (
    "A simulation compares six ways to schedule AI training and tests how operators can measure "
    "carbon savings per unit of work without counting delayed jobs."
)
DOI = "10.5281/zenodo.25634124"
PAPER_TITLE = "Same work, less carbon? Scheduling AI training under uncertainty and verifying emissions savings"
DATE_ISO, DATE_TEXT = "2026-12-25", "25 December 2026"
sys.path.insert(0, str(ROOT / "src"))

from dcflex.study import CONTROLLER_ORDER, DESIGN_LABELS  # noqa: E402
from dcflex.verify import DESIGNS  # noqa: E402
from dcflex.controllers import CARBON_PRICE  # noqa: E402
from dcflex.world import LEVELS, P_CAP, SCENARIOS  # noqa: E402

MINUS = "\u2212"
SHORT = {
    "asap": "Status quo: every job at once, full power",
    "cap": "Fixed 70% power cap",
    "threshold": "Carbon threshold rule",
    "mpc": "Model predictive control, point forecasts",
    "smpc": "Proposed: stochastic model predictive control",
    "oracle": "Perfect-forecast benchmark",
}
SCEN_SHORT = {"base": "Base", "coal": "Coal margin", "busy": "Busy cluster", "tight": "Tight deadlines"}


def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x: float, digits: int = 1) -> str:
    return "–" if _bad(x) else f"{x:.{digits}f}".replace("-", MINUS)


def signed(x: float, digits: int = 1) -> str:
    if _bad(x):
        return "–"
    s = f"{x:+.{digits}f}"
    return s.replace("-", MINUS) if float(s) != 0 else s[1:]


def pctc(x: float, digits: int = 1) -> str:
    """A signed percentage change: −14.1%."""
    return "–" if _bad(x) else signed(x, digits) + "%"


def big(x: float) -> str:
    return "–" if _bad(x) else f"{x:,.0f}".replace("-", MINUS)


def fill(template: str, values: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key not in values:
            raise KeyError(f"template placeholder {{{{{key}}}}} has no value")
        return str(values[key])

    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def protect_math(text: str):
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"@@MATH{len(store) - 1}@@"

    text = re.sub(r"\$\$.+?\$\$", keep, text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$", keep, text)
    return text, store


def restore_math(text: str, store) -> str:
    def put(m):
        s = store[int(m.group(1))]
        if s.startswith("$$"):
            return "\\[" + html.escape(s[2:-2], quote=False) + "\\]"
        return "\\(" + html.escape(s[1:-1], quote=False) + "\\)"

    return re.sub(r"@@MATH(\d+)@@", put, text)


def render_paper() -> str:
    import markdown

    src = (ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    src = re.sub(r"\A---\n.*?\n---\n", "", src, flags=re.S)
    src = src.replace("](../figures/", "](figures/")
    body, store = protect_math(src)
    out = markdown.markdown(body, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    out = restore_math(out, store)
    # Put figure captions on the same page as the corresponding graph.
    out = re.sub(r'<p>(<img [^>]*>)</p>\s*<p><em>(Figure [^<]*)</em></p>',
                 r'<figure class="paper-figure">\1<figcaption>\2</figcaption></figure>', out)
    return out


def load():
    sc = pd.read_csv(RESULTS / "summary_controllers.csv")
    sd = pd.read_csv(RESULTS / "summary_designs.csv")
    key = json.loads((RESULTS / "key_numbers.json").read_text(encoding="utf-8"))
    cp_path = RESULTS / "raw_carbon_price.csv.gz"
    cp = pd.read_csv(cp_path) if cp_path.exists() else None
    demo = json.loads((RESULTS / "demo.json").read_text(encoding="utf-8"))
    return sc, sd, key, cp, demo


def main_table(sc: pd.DataFrame) -> str:
    scen = [s for s in SCENARIOS if s in set(sc.scenario)]
    q = sc.set_index(["scenario", "controller"])
    rows = []
    for c in CONTROLLER_ORDER:
        if c == "asap":
            continue
        cls = ' class="hl"' if c == "smpc" else (' class="bench"' if c == "oracle" else "")
        cells = []
        for s in scen:
            r = q.loc[(s, c)]
            cells.append(f'{pctc(r.carbon_change)} / {pctc(r.cost_change)}')
        r = q.loc[("base", c)]
        cells += [pctc(r.energy_change), f"{num(r.late_share, 2)}%", "–" if c == "oracle" else f"{num(r.oracle_share, 0)}%"]
        rows.append(f'<tr{cls}><th scope="row">{html.escape(SHORT[c])}</th>'
                    + "".join(f'<td class="num">{x}</td>' for x in cells) + "</tr>")
    head = "".join(f'<th class="num">{SCEN_SHORT[s]}</th>' for s in scen)
    return ('<div class="table-scroll"><table><thead><tr><th rowspan="2">Controller</th>'
            f'<th colspan="{len(scen)}" class="num" style="text-align:center">Change in emissions / cost per unit of work</th>'
            '<th colspan="3" class="num" style="text-align:center">Base scenario</th></tr>'
            f'<tr>{head}<th class="num">Energy per unit of work</th><th class="num">Jobs late</th>'
            '<th class="num">Share of the perfect-foresight saving</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>"
            '<p class="sans" style="color:var(--ink-2);font-size:.84rem">Mean change against the status quo on the same '
            "simulated month (same jobs, weather and grid), per accelerator-hour of useful work (training plus inference), "
            "over 28 days. Status quo jobs late in the base scenario: "
            f"{num(q.loc[('base', 'asap')].late_share, 2)}%. Monte Carlo standard errors are in the paper (largest emissions SE "
            f"{num(sc[sc.controller != 'asap'].carbon_change_se.max(), 3)} points).</p>")


def verify_table(sd: pd.DataFrame) -> str:
    scen = [s for s in SCENARIOS if s in set(sd.scenario)]
    q = sd.set_index(["scenario", "design"])
    rows = []
    for d in DESIGNS:
        cls = ' class="hl"' if d == "pod_split" else ""
        cells = []
        for s in scen:
            r = q.loc[(s, d)]
            cells += [signed(r.bias, 1), num(r.rmse, 1), f"{num(r.coverage, 0)}%"]
        rows.append(f'<tr{cls}><th scope="row">{html.escape(DESIGN_LABELS[d])}</th>'
                    + "".join(f'<td class="num">{x}</td>' for x in cells) + "</tr>")
    head1 = "".join(f'<th colspan="3" class="num" style="text-align:center">{SCEN_SHORT[s]}: true change '
                    f'{pctc(q.loc[(s, DESIGNS[0])].truth)}</th>' for s in scen)
    head2 = '<th class="num">Mean error</th><th class="num">RMSE</th><th class="num">90% coverage</th>' * len(scen)
    return ('<div class="table-scroll"><table><thead><tr><th rowspan="2">Verification design</th>' + head1 + "</tr><tr>"
            + head2 + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            '<p class="sans" style="color:var(--ink-2);font-size:.84rem">What each design would report as the proposed '
            "controller's change in emissions per unit of work, against the true change from running the same month "
            "twice. Errors in percentage points; coverage: share of 90% intervals that contain the true change.</p>")


def site_values() -> dict:
    sc, sd, key, cp, demo = load()
    reps = key["reps"]
    v = {"doi": DOI, "base_url": BASE_URL, "repo_url": REPO_URL, "paper_title": PAPER_TITLE, "date_iso": DATE_ISO,
         "date_slash": DATE_ISO.replace("-", "/"), "date_text": DATE_TEXT,
         "table_main": main_table(sc), "table_verify": verify_table(sd),
         "replicates_total": f"{sum(reps.values()):,}", "simulations": f"{key['simulations']:,}",
         "minutes": key["minutes"], "hours": num(key["minutes"] / 60, 1), "workers": key["workers"],
         "secs_per_rep": num(key["seconds_per_replicate"], 0),
         "carbon_price": f"{CARBON_PRICE:.0f}", "p_cap": big(P_CAP),
         "thr_60": f"{100 * LEVELS[0] ** SCENARIOS['base'].alpha:.0f}%"}
    for s, n in reps.items():
        v[f"reps_{s}"] = n
    for s, n in key["verified"].items():
        v[f"verified_{s}"] = n
    v["reps_text"] = (f"{sum(reps.values()):,} simulated 28-day months of a 1,000-accelerator facility "
                      f"({', '.join(f'{n} {SCENARIOS[s].label.lower()}' for s, n in reps.items())}), each run under "
                      f"every controller on the same jobs, weather and grid")
    # controllers: cc_smpc (base), cc_smpc_busy (every scenario) ...
    for _, r in sc.iterrows():
        for suffix in ([""] if r.scenario == "base" else []) + [f"_{r.scenario}"]:
            c = r.controller
            v[f"uc_{c}{suffix}"] = pctc(r.useful_change, 2)
            v[f"wd_{c}{suffix}"] = pctc(r.work_change, 2)
            v[f"diff_{c}{suffix}"] = signed(r.vs_point, 3)
            v[f"diffse_{c}{suffix}"] = num(r.vs_point_se, 3)
            v[f"pricegap_{c}{suffix}"] = signed(r.cost_vs_point, 3)
            v[f"late_n_{c}{suffix}"] = int(r.late_months)
            v[f"cc_{c}{suffix}"] = pctc(r.carbon_change)
            v[f"ccabs_{c}{suffix}"] = f"{num(abs(r.carbon_change), 1)}%"
            v[f"ccse_{c}{suffix}"] = num(r.carbon_change_se, 2)
            v[f"ccp10_{c}{suffix}"] = pctc(r.carbon_change_p10)
            v[f"ccp90_{c}{suffix}"] = pctc(r.carbon_change_p90)
            v[f"kc_{c}{suffix}"] = pctc(r.cost_change)
            v[f"kcabs_{c}{suffix}"] = f"{num(abs(r.cost_change), 1)}%"
            v[f"kcse_{c}{suffix}"] = num(r.cost_change_se, 2)
            v[f"ec_{c}{suffix}"] = pctc(r.energy_change)
            v[f"ecabs_{c}{suffix}"] = f"{num(abs(r.energy_change), 1)}%"
            v[f"wc_{c}{suffix}"] = pctc(r.work_change)
            v[f"wcabs_{c}{suffix}"] = f"{num(abs(r.work_change), 1)}%"
            v[f"late_{c}{suffix}"] = f"{num(r.late_share, 2)}%"
            v[f"latemax_{c}{suffix}"] = f"{num(r.late_share_max, 1)}%"
            v[f"capped_{c}{suffix}"] = f"{num(r.capped_share, 0)}%"
            v[f"oshare_{c}{suffix}"] = f"{num(r.oracle_share, 0)}%"
            v[f"int_{c}{suffix}"] = num(1000 * r.intensity, 0)
            v[f"cu_{c}{suffix}"] = num(r.cost_unit, 0)
            v[f"eu_{c}{suffix}"] = num(r.energy_unit, 3)
            v[f"pue_{c}{suffix}"] = num(r.pue, 3)
            v[f"secs_{c}{suffix}"] = num(r.seconds, 0)
            v[f"grid_{r.scenario}"] = num(1000 * r.grid_carbon, 0)
            v[f"price_{r.scenario}"] = num(r.grid_price, 0)
    # verification designs: vb_pod_split (base), vb_pod_split_busy ...
    for _, r in sd.iterrows():
        for suffix in ([""] if r.scenario == "base" else []) + [f"_{r.scenario}"]:
            d = r.design
            v[f"vb_{d}{suffix}"] = signed(r.bias, 1)
            v[f"vbabs_{d}{suffix}"] = num(abs(r.bias), 1)
            v[f"vrmse_{d}{suffix}"] = num(r.rmse, 1)
            v[f"vmae_{d}{suffix}"] = num(r.mae, 1)
            v[f"vcov_{d}{suffix}"] = f"{num(r.coverage, 0)}%"
            v[f"vwid_{d}{suffix}"] = num(r.width, 1)
            v[f"vsign_{d}{suffix}"] = f"{num(r.wrong_sign, 0)}%"
            v[f"vw2_{d}{suffix}"] = f"{num(r.within_2pt, 0)}%"
            v[f"vest_{d}{suffix}"] = pctc(r.estimate)
            v[f"vtruth{suffix}"] = pctc(r.truth)
    # internal carbon price (coal grid)
    if cp is not None:
        g = cp.groupby("carbon_price")[["carbon_change", "cost_change"]].mean()
        v["cp_reps"] = int(cp.rep.nunique())
        for p, r in g.iterrows():
            v[f"cp_cc_{int(p)}"] = pctc(r.carbon_change)
            v[f"cp_kc_{int(p)}"] = pctc(r.cost_change)
        # Pair the *same* coal-margin months, keeping immediate dispatch as
        # the common denominator for both changes. Reject duplicate rows.
        for col, short in (("carbon_change", "cc"), ("cost_change", "kc")):
            wide = cp.pivot(index="rep", columns="carbon_price", values=col)
            if wide.isna().any().any():
                raise ValueError("Incomplete paired price results")
            for start, end in ((0, 100), (100, 400)):
                change = wide[end] - wide[start]
                v[f"cp_delta_{short}_{end}"] = signed(change.mean(), 2)
                v[f"cp_se_{short}_{end}"] = num(change.sem(), 2)
        v["cp_loss_400"] = num(g.loc[400, "cost_change"] - g.loc[100, "cost_change"], 2)
    else:
        v["cp_reps"] = 0
    # the week in Figure 1
    w = next(x for x in demo["worlds"] if x["scenario"] == "base" and x["rep"] == 0)
    week = np.array(w["carbon"][24 * 7:24 * 14])
    v["week_cmin"], v["week_cmax"] = big(week.min()), big(week.max())
    # headline tiles
    v["tile_1"] = v["cc_smpc"]
    v["tile_1_text"] = "change in emissions per unit of useful work"
    v["tile_2"] = v["kc_smpc"]
    v["tile_2_text"] = "change in electricity cost per unit of useful work"
    v["tile_3"] = v["wd_smpc"]
    v["tile_3_text"] = "change in training work completed during the 28 days"
    v["og_description"] = (f"In {v['reps_base']} simulated months on the base grid, stochastic scheduling reduced "
                           f"emissions per unit of work by {v['ccabs_smpc']} and electricity cost per unit by "
                           f"{v['kcabs_smpc']}. Explore the trade-offs and test six ways to measure the saving.")
    return v


def model_json(sc: pd.DataFrame, sd: pd.DataFrame, key: dict) -> dict:
    def clean(df, cols):
        out = []
        for _, r in df.iterrows():
            out.append({c: (r[c] if isinstance(r[c], str) else (None if not np.isfinite(r[c]) else round(float(r[c]), 5)))
                        for c in cols})
        return out

    grid = {s: {"carbon": round(float(1000 * g.grid_carbon.mean()), 1), "price": round(float(g.grid_price.mean()), 2)}
            for s, g in sc[sc.controller == "asap"].groupby("scenario")}
    return {"scenarios": {k: s.label for k, s in SCENARIOS.items() if k in key["reps"]}, "reps": key["reps"],
            "grid": grid,
            "controllers": clean(sc, ["scenario", "controller", "carbon_change", "carbon_change_se", "carbon_change_p10",
                                      "carbon_change_p90", "cost_change", "cost_change_se", "cost_change_p10",
                                      "cost_change_p90", "energy_change", "late_share", "capped_share", "oracle_share",
                                      "intensity", "cost_unit"]),
            "designs": clean(sd, ["scenario", "design", "truth", "bias", "rmse", "coverage", "width", "within_2pt",
                                  "wrong_sign"])}


def main() -> None:
    values = site_values()
    if "--draft" not in sys.argv:
        doc = (ROOT / "paper/paper.md").read_text(encoding="utf-8")
        if re.search(r"\[\[CHECK|\{\{\w+\}\}", doc):
            raise ValueError("Resolve paper placeholders first.")
    for frag in sorted((SITE / "fragments").glob("*.html")):
        values[frag.stem + "_html"] = fill(frag.read_text(encoding="utf-8"), values)

    (DOCS / "assets").mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "figures", DOCS / "figures", dirs_exist_ok=True)
    for f in (SITE / "assets").iterdir():
        shutil.copy(f, DOCS / "assets" / f.name)
    shutil.copy(RESULTS / "demo.json", DOCS / "assets" / "demo.json")
    shutil.copy(ROOT / "CITATION.bib", DOCS / "citation.bib")
    for name in ("summary_controllers.csv", "summary_designs.csv"):
        shutil.copy(RESULTS / name, DOCS / "assets" / name)
    sc, sd, key, _, _ = load()
    (DOCS / "assets" / "model.json").write_text(json.dumps(model_json(sc, sd, key), separators=(",", ":"),
                                                           allow_nan=False), encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    draft = "--draft" in sys.argv     # for trial runs: build even if claims are still marked for checking

    def checked(page: str, name: str) -> None:
        marks = sorted(set(re.findall(r"\[\[CHECK[^\]]*\]\]", page)))
        if marks and not draft:
            raise SystemExit(f"{name}: claims still marked for checking: {', '.join(marks)}")

    for name in ("index", "brief"):
        page = fill((SITE / f"{name}.template.html").read_text(encoding="utf-8"), values)
        checked(page, f"site/{name}")
        if name == "index":
            # Support opening docs/index.html directly, including offline via file://.
            tags = []
            for element, source in (("dcflex-replay", "demo.json"), ("dcflex-study", "model.json")):
                data = (DOCS / "assets" / source).read_text(encoding="utf-8").replace("<", r"\u003c")
                tags.append(f'<script type="application/json" id="{element}">{data}</script>')
            page = page.replace('<script src="assets/demo.js">', "\n".join(tags) + '\n<script src="assets/demo.js">')

        (DOCS / f"{name}.html").write_text(page, encoding="utf-8", newline="\n")

    paper_html = render_paper()
    left = re.findall(r"\{\{\w+\}\}", paper_html)
    if left:
        raise SystemExit(f"paper/paper.md still has unfilled placeholders: {sorted(set(left))}")
    checked(paper_html, "paper/paper.md")
    values_paper = dict(values, paper_body=paper_html, paper_description=html.escape(PAPER_DESCRIPTION, quote=True))
    paper = fill((SITE / "paper.template.html").read_text(encoding="utf-8"), values_paper)
    (DOCS / "paper.html").write_text(paper, encoding="utf-8", newline="\n")
    print("site written to", DOCS)

    from zipfile import ZIP_DEFLATED, ZipFile
    with ZipFile(DOCS / "source.zip", "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for folder in ("paper", "experiments", "results", "site", "figures", "src", "tests"):
            for asset in sorted((ROOT/folder).rglob("*")):
                if (asset.is_file() and not set(asset.parts).intersection({"__pycache__", ".pytest_cache"})
                    and asset.suffix in {".py", ".txt", ".html", ".js", ".css", ".png", ".md", ".json", ".gz", ".csv"}
                    and ".partial." not in asset.name):
                    z.write(asset, "ai-datacenter-energy/" + asset.relative_to(ROOT).as_posix())
        for name in ("pyproject.toml", "LICENSE", "README.md", "CITATION.cff", "project.json", "CITATION.bib"):
            z.write(ROOT/name, "ai-datacenter-energy/" + name)
    if "--no-pdf" not in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from build_pdf import print_pdf

        try:
            print("PDF written to", print_pdf(DOCS / "paper.html", DOCS / "paper.pdf"))
        except Exception as err:
            raise RuntimeError("The PDF could not be produced") from err


if __name__ == "__main__":
    main()
