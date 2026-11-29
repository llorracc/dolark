"""Summary tables of run_dolark.py's results: python summarize.py results/R1 [results/R2 ...] > SUMMARY.md"""

import glob
import json
import os
import sys

CELLS = ["baseline", "riskiest", "low-risk"]


def load(folder):
    runs = []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(f) as fh:
            runs.append(json.load(fh))
    return runs


def fmt(x, spec):
    return "—" if x is None else format(x, spec)


def table(runs, task):
    rows = [r for r in runs if r["task"] == task]
    rows.sort(key=lambda r: (CELLS.index(r["cell"]), r["start"] != "time_iteration", r["rule_points"],
                             r["population_points"]))
    head = ["cell", "start", "rule pts", "pop pts", "K", "r", "w", "mean a", "mean a − K", "Gini", "top 1%",
            "i≤1e-12", "i≤1e-10", "i≤1e-8", "i≤1e-6", "bottom node", "ITI conv"]
    if task == "steady":
        head += ["root ok", "evals"]
    head += ["start s", "solve s", "total s", "peak GB"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        d = r.get("distribution", {})
        lim = d.get("share_choosing_i_at_or_below", {})
        solve = r.get("seconds_equilibrium") if task == "fixed" else (
            (r.get("seconds_root") or 0) + (r.get("seconds_final_equilibrium") or 0))
        cells = [r["cell"], r["start"], str(r["rule_points"]), str(r["population_points"]),
                 fmt(r.get("K"), ".4f"), fmt(r.get("r"), ".5f"), fmt(r.get("w"), ".4f"),
                 fmt(d.get("mean_assets"), ".4f"), fmt(r.get("residual_mean_assets_minus_K"), "+.4f"),
                 fmt(d.get("gini"), ".4f"), fmt(d.get("share_of_richest_1pc"), ".4f")]
        cells += [fmt(lim.get(k), ".4%") for k in ("1e-12", "1e-10", "1e-08", "1e-06")]
        cells += [fmt(d.get("mass_at_bottom_node"), ".4%"), str(r.get("iti_converged"))]
        if task == "steady":
            cells += [str(r.get("root_success")), str(r.get("root_evaluations"))]
        cells += [fmt(r.get("seconds_starting_rule"), ".0f"), fmt(solve, ".0f"), fmt(r.get("seconds_total"), ".0f"),
                  fmt(r.get("peak_memory_gb"), ".2f")]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


for folder in sys.argv[1:]:
    runs = load(folder)
    if not runs:
        continue
    print(f"## {os.path.basename(os.path.normpath(folder))}\n")
    for task, title in (("fixed", "At the fixed K"), ("steady", "find_steady_state's equilibrium")):
        if any(r["task"] == task for r in runs):
            print(f"### {title}\n\n{table(runs, task)}\n")
