"""Independent, read-only checks for the 400-world AI facility study.

Run python experiments/audit.py results --all [--assets docs/assets].
Optional tables are checked when present. Use --all to require the full pipeline.
Use --checkpoint for the two partial CSVs and no other tables.
"""
import argparse
import csv
import gzip
import json
import math
import statistics as st
import sys
from pathlib import Path

SCEN = ("base", "busy", "coal", "tight")
CTRL = ("asap", "cap", "threshold", "mpc", "smpc", "oracle")
DESIGN = ("before_after", "baseline", "switch_1d", "switch_2d", "switch_4d", "pod_split")
PRICES = (0, 25, 50, 100, 200, 400)
mean = st.fmean


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(x, y, label, tol=1e-8):
    require(math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, abs_tol=tol, rel_tol=1e-11),
            f"{label}: actual {x} vs expected {y}")


def table(path, ids, required_columns=None):
    out = {}
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig", newline="") as f:
        for n, row in enumerate(csv.DictReader(f), 2):
            key = tuple(int(row[k]) if k in ("rep", "carbon_price") else row[k] for k in ids)
            require(key not in out, f"Duplicate {path.name} {key}")
            out[key] = {k: float(v) for k, v in row.items()
                        if k not in ids and (required_columns is None or k in required_columns)}
            require(all(map(math.isfinite, out[key].values())), f"Non-finite {path.name}:{n}")
    return out


def check_keys(actual, expected, title):
    a, b = set(actual), set(expected)
    require(a == b, f"{title}: missing {list(b-a)[:3]}, unexpected {list(a-b)[:3]}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def se(data):
    return st.stdev(data) / math.sqrt(len(data))


def change(g, base, k):
    return 100 * (g[k] / base[k] - 1)


def controller_summary(groups, c):
    rows = [g[c] for g in groups]
    stats = {k: mean(r[k] for r in rows) for k in (
        "intensity", "cost_unit", "energy_unit", "carbon_t", "cost", "energy_mwh", "pue",
        "peak_kw", "curtail", "seconds", "grid_carbon", "grid_price")}
    for metric, word in zip(("intensity", "cost_unit", "energy_unit", "work"), ("carbon", "cost", "energy", "work")):
        d = [change(g[c], g["asap"], metric) for g in groups]
        field = word + "_change"
        stats[field] = mean(d)
        if word != "work":
            stats[field + "_se"] = se(d)
        else:
            stats[field + "_min"] = min(d)
        if word in ("carbon", "cost"):
            cuts = st.quantiles(d, n=10, method="inclusive")
            stats[field + "_p10"], stats[field + "_p90"] = cuts[0], cuts[-1]
    stats.update(reps=len(rows),
                 late_share=100 * mean(r["late_share"] for r in rows),
                 late_share_max=100 * max(r["late_share"] for r in rows),
                 late_hours=mean([r["late_hours"] for r in rows if r["late_share"] > 0] or [0]),
                 capped_share=100 * mean(r["capped_share"] for r in rows),
                 oracle_share=st.median(100*(g["asap"]["intensity"]-g[c]["intensity"]) /
                                        (g["asap"]["intensity"]-g["oracle"]["intensity"]) for g in groups))
    return stats


def design_summary(data):
    errors = [100 * (r["estimate"] - r["truth"]) for r in data]
    p = mean(r["lo"] <= r["truth"] <= r["hi"] for r in data)
    return dict(reps=len(data), truth=100*mean(r["truth"] for r in data),
                estimate=100*mean(r["estimate"] for r in data), bias=mean(errors), bias_se=se(errors),
                sd=st.stdev(errors), rmse=math.sqrt(mean(e*e for e in errors)), mae=mean(map(abs,errors)),
                coverage=100*p, coverage_se=100*math.sqrt(p*(1-p)/len(data)),
                width=100*mean(r["hi"] - r["lo"] for r in data),
                wrong_sign=100*mean((r["truth"]*r["estimate"] < 0) or
                                    ((r["truth"] == 0) != (r["estimate"] == 0)) for r in data),
                within_2pt=100*mean(abs(e) <= 2 for e in errors))


def audit_prices(data, runs):
    check_keys(data, [("coal", r, p) for r in range(30) for p in PRICES], "carbon prices")
    for r in range(30):
        a, b = (runs["coal",r,c] for c in ("asap","smpc"))
        z = data["coal",r,100]
        for k, metric in zip(("carbon_change","cost_change","energy_change"), ("intensity","cost_unit","energy_unit")):
            close(z[k], change(b, a, metric), ("price at 100", r, k))
        close(z["late_share"], 100*b["late_share"], ("price at 100", r, "late"))
    for p in PRICES:
        rows = [data["coal",r,p] for r in range(30)]
        print(f"Coal price {p:3} per tonne: " + ", ".join(
            f"{k} {mean(d):.3f}% (SE {se(d):.3f})"
            for k in ("carbon_change","cost_change","energy_change","late_share")
            for d in [[row[k] for row in rows]]))


def audit_demo(demo, runs, ver):
    levels = demo["levels"]
    require(demo["hours"] == 672 and demo["n_gpu"] == 1000 and levels == [0.6,0.7,0.85,1], "demo constants")
    worlds = {(w["scenario"], w["rep"]): w for w in demo["worlds"]}
    require(len(worlds) == len(demo["worlds"]) == 6, "Expected six distinct worlds")
    check_keys(worlds, [(s,0) for s in SCEN] + [("base",1),("base",2)], "demo worlds")
    worst = 0
    for (s, n), w in worlds.items():
        check_keys(w["runs"], CTRL, (s,n,"replay"))
        require(all(len(w[k]) == 672 for k in ("carbon","price","temp","pue","infer")), "demo grid lengths")
        for c, r in w["runs"].items():
            key = s, n, c
            require(len(r["kw"]) == 672 and len(r["gpus"]) == 4 and all(len(g) == 672 for g in r["gpus"]), key)
            require(min(r["kw"]) >= 0 and max(r["kw"]) <= 1150, (key,"power"))
            for k, value in r["kpi"].items():
                if k == "study_intensity":
                    close(value, runs[key]["intensity"], (key,k), 5.01e-6)
                elif k in runs[key]:
                    close(value, runs[key][k], (key,k), 5.01e-6)
            if "study_intensity" in r:
                close(r["study_intensity"], runs[key]["intensity"], (key,"study_intensity"), 5.01e-6)
            work = sum(min(x, 1000) for x in w["infer"]) + sum(sum(g)*u**w["alpha"] for g,u in zip(r["gpus"], levels))
            kg = sum(p*k for p,k in zip(r["kw"],w["carbon"])) / 1000
            worst = max(worst, abs(kg/work/r["kpi"]["intensity"]-1))
        v = w["verify"]
        require(bool(v) == (s in SCEN[:2]), (s,n,"verify"))
        if v:
            check_keys(v["designs"], DESIGN, "demo verification designs")
            for d, fields in v["designs"].items():
                for k, z in dict(truth=v["truth"], **fields).items():
                    close(z, ver[s,n,d][k], (s,n,d,k), 5.01e-6)
    for s in SCEN[:2]:
        for d in DESIGN:
            expected = [100*(ver[s,n,d]["estimate"]-ver[s,n,d]["truth"]) for n in range(100)]
            got = demo["errors"][s][d]
            require(len(got) == 100, (s,d,"error count"))
            for a,b in zip(sorted(got), sorted(expected)):
                close(a,b,(s,d,"errors"), 0.005001)
    print(f"36 replayed runs, max hourly reconstruction error {100*worst:.5f}%")
    require(worst < 0.005, "Replay intensity fails browser tolerance")


def compare(data, calculated, name, rounded=False):
    check_keys(data, calculated, name)
    extra = set()
    for key, row in data.items():
        if not rounded:
            require(set(calculated[key]) <= set(row), f"{key}: missing columns {sorted(set(calculated[key])-set(row))}")
        for field, value in row.items():
            if field not in calculated[key]:
                extra.add(field)
                continue
            close(value, calculated[key][field], (name, key,field), 5.01e-6 if rounded else 1e-8)
    print(f"Verified {name} ({len(data)} rows)")
    if extra:
        print("  Additional columns not compared:", ", ".join(sorted(extra)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("--assets",type=Path,help="Explicit demo asset directory, e.g. docs/assets")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint",action="store_true")
    mode.add_argument("--all",action="store_true",help="Require carbon price, demo, controller/design summaries and key numbers")
    args = p.parse_args()
    root = args.results
    suffix = ".partial.csv.gz" if args.checkpoint else ".csv.gz"
    runs = table(root/("raw_runs"+suffix), ["scenario","rep","controller"])
    ver = table(root/("raw_verify"+suffix), ["scenario","rep","design"])
    counts = {s: len({r for scenario,r,_ in runs if scenario == s}) for s in SCEN}
    print(f"{sum(counts.values())}/400 {counts}, {len(runs)} controller rows, {len(ver)} verification rows")
    require(all(2 <= x <= 100 and (args.checkpoint or x == 100) for x in counts.values()), "Incomplete main run")
    check_keys(runs, [(s,n,c) for s in SCEN for n in range(counts[s]) for c in CTRL], "runs")
    check_keys(ver, [(s,n,d) for s in SCEN[:2] for n in range(counts[s]) for d in DESIGN], "verification")
    controllers, designs = {}, {}
    for s in SCEN:
        groups = [{c:runs[s,n,c] for c in CTRL} for n in range(counts[s])]
        for n,g in enumerate(groups):
            a = g["asap"]
            for c,b in g.items():
                label = s,n,c
                require(0 < b["work"] < b["useful"] <= 672000.01 and 0 < b["peak_kw"] <= 1150.0001, label)
                require(0 <= b["late_share"] <= 1 and 0 <= b["capped_share"] <= 1.000001, label)
                close(b["late_share"]*b["jobs_due"],round(b["late_share"]*b["jobs_due"]), (label,"late count"))
                close(b["useful"]-b["work"], a["useful"]-a["work"], (label, "inference"))
                for k in ("grid_carbon","grid_price","temp","jobs_due"):
                    close(b[k],a[k], (label,k))
                for k,t in (("intensity","carbon_t"),("cost_unit","cost"),("energy_unit","energy_mwh")):
                    close(b[k],1000*b[t]/b["useful"], (label,k))
                close(b["pue"], b["energy_mwh"]/b["it_mwh"], (label,"pue"))
            if s in SCEN[:2]:
                for d in DESIGN:
                    z = ver[s,n,d]
                    close(z["truth"], g["smpc"]["intensity"]/a["intensity"]-1, (s,n,d,"truth"))
                    require(z["lo"] <= z["hi"], (s,n,d,"reversed interval"))
        for c in CTRL:
            controllers[s,c] = controller_summary(groups,c)
        z = controllers[s,"smpc"]
        paired = [100*(g["smpc"]["intensity"]-g["mpc"]["intensity"])/g["asap"]["intensity"] for g in groups]
        beats = sum(g["smpc"]["intensity"] < g["oracle"]["intensity"] for g in groups)
        print(f"{s}: SMPC changes vs ASAP " + ", ".join(
            f"{k} {z[k+'_change']:.3f}% (MCSE {z[k+'_change_se']:.3f})" for k in ("carbon","cost","energy")))
        print(f"  work {z['work_change']:.3f}% min {z['work_change_min']:.3f}%, late share {z['late_share']:.4f}% max {z['late_share_max']:.4f}%, "
              f"paired carbon vs MPC {mean(paired):.3f} pp (MCSE {se(paired):.3f}), beats oracle on carbon {beats}/{len(groups)}")
        if s in SCEN[:2]:
            for d in DESIGN:
                v = designs[s,d] = design_summary([ver[s,n,d] for n in range(counts[s])])
                print(f"  {d:<13} bias {v['bias']:7.3f} (MCSE {v['bias_se']:.3f}) RMSE {v['rmse']:6.3f} "
                      f"90% coverage {v['coverage']:4.1f}% (MCSE {v['coverage_se']:.2f}) width {v['width']:.2f} within 2pp {v['within_2pt']:.1f}%")
    if args.checkpoint:
        print("Checkpoint only. No final outputs tested.")
        return
    meta = read(root/"run_meta.json")
    require(meta["reps"] == counts and set(meta["verified"]) == set(SCEN[:2]) and meta["proposed"] == "smpc", "Metadata mismatch")
    check_keys(meta["controllers"],CTRL,"controllers")
    check_keys(meta["designs"],DESIGN,"designs")
    for name,dim,calc in [("controllers","controller",controllers), ("designs","design",designs)]:
        f = root/f"summary_{name}.csv"
        if args.all or f.exists():
            compare(table(f,["scenario",dim],next(iter(calc.values()))),calc,name)
    cp = root/"raw_carbon_price.csv.gz"
    if args.all or cp.exists():
        audit_prices(table(cp,["scenario","rep","carbon_price"]),runs)
    key = root/"key_numbers.json"
    if args.all or key.exists():
        k = read(key)
        require(k["reps"] == counts and k["verified"] == {"base":100,"busy":100} and k["simulations"] == 2400
                and k["workers"] == meta["workers"] and k["minutes"] == round(meta["seconds"]/60), "Key numbers mismatch")
    demo = root/"demo.json"
    if args.all or demo.exists() or args.assets:
        audit_demo(read(demo),runs,ver)
    if args.assets:
        require(read(demo) == read(args.assets/"demo.json"), "Built demo data differ from results")
        model = read(args.assets/"model.json")
        require(model["reps"] == counts, "Demo model replication counts")
        for name,dim,calc in [("controllers","controller",controllers), ("designs","design",designs)]:
            data = {(r["scenario"],r[dim]):{k:v for k,v in r.items() if k not in ("scenario",dim)} for r in model[name]}
            require(len(data)==len(model[name]), "Duplicate model rows")
            compare(data,calc,"model."+name,rounded=True)
        for s in SCEN:
            close(model["grid"][s]["carbon"],1000*controllers[s,"asap"]["grid_carbon"],s+" grid carbon",0.050001)
            close(model["grid"][s]["price"],controllers[s,"asap"]["grid_price"],s+" grid price",0.005001)
    print("PASS: final raw data and all requested/present outputs agree.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, ArithmeticError, OSError) as e:
        sys.exit(f"FAIL: {type(e).__name__}: {e}")
