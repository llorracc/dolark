"""DolARK's own route for the Aiyagari (1994) REMARK, one cell and one grid per process.

Two routes:

  R1  "as released": dolark b0eef38, dolo 0.4.9.20, dolang 0.0.20, untouched. The rule's grid is a
      uniform !Cartesian grid of --points points over the model's domain [-B, a_max]; time iteration and
      improved time iteration use their default cubic interpolation, and the population is computed on
      the rule's grid. This is what a DolARK user gets.
  R2  DolARK's functions with one change: interp_method="linear" in equilibrium()'s two solver calls
      (and in get_starting_rule, which would otherwise fail on the same grid). The rule is solved on the
      input file's uneven grid; the population is computed on a uniform grid of --pop-points points
      over [-B, a_max], passed as equilibrium()'s own `grids=` argument.

Two tasks:

  fixed   equilibrium() at the cell's fixed capital K, from the rule find_steady_state starts from
          (get_starting_rule): DolARK's residual (mean assets - K) and its stationary distribution.
  steady  find_steady_state's equilibrium, reproduced step for step (equilibrium.py:138-250) so that
          scipy.optimize.root's success flag and evaluation count can be reported.

Both start from get_starting_rule. As released it runs improved time iteration from the model file's
rule (save nothing), which diverges on this model (NaN by its 19th iteration, then 1,000 iterations
before it returns); --start time_iteration uses get_starting_rule(method="time_iteration") instead,
the released alternative, and is the default here. --start default records the released behavior.

Writes one JSON file to --out.
"""

import argparse
import json
import os
import re
import resource
import time

import numpy as np

THRESHOLDS = (1e-12, 1e-10, 1e-8, 1e-6)

parser = argparse.ArgumentParser()
parser.add_argument("--route", choices=["R1", "R2"], required=True)
parser.add_argument("--task", choices=["fixed", "steady"], required=True)
parser.add_argument("--cell", required=True)
parser.add_argument("--points", type=int, required=True, help="points of the rule's grid")
parser.add_argument("--pop-points", type=int, default=None, help="R2: points of the population's uniform grid")
parser.add_argument("--inputs", required=True, help="the folder holding fixed_prices.json and the model files")
parser.add_argument("--start", choices=["default", "time_iteration"], default="time_iteration",
                    help="the rule find_steady_state starts from: get_starting_rule() as released (improved time "
                         "iteration from the model file's rule, which diverges on this model), or "
                         "get_starting_rule(method='time_iteration'), the released alternative")
parser.add_argument("--out", required=True)
args = parser.parse_args()

t_start = time.time()

import scipy.optimize  # noqa: E402

import dolark.equilibrium as deq  # noqa: E402
from dolark import HModel  # noqa: E402
from dolo import improved_time_iteration, time_iteration, ergodic_distribution  # noqa: E402
from dolo.numeric.grids import UniformCartesianGrid  # noqa: E402

t_imported = time.time()

with open(os.path.join(args.inputs, "fixed_prices.json")) as f:
    cells = {c["name"]: c for c in json.load(f)["cells"]}
cell = cells[args.cell]

# ---- the model file
if args.route == "R1":
    source = os.path.join(args.inputs, cell["model_files_by_rule_points"]["100"])
    text = open(source).read()
    text, n = re.subn(
        r"grid: !NonUniformCartesian\n\s+- \[.*?\]\n",
        f"grid: !Cartesian\n        orders: [{args.points}]\n",
        text,
        flags=re.S,
    )
    assert n == 1, "the input file's grid block was not found"
else:
    source = os.path.join(args.inputs, cell["model_files_by_rule_points"][str(args.points)])
    text = open(source).read()

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
model_file = os.path.splitext(args.out)[0] + ".yaml"
with open(model_file, "w") as f:
    f.write(text)

hm = HModel(model_file)
m0 = hm.calibration["exogenous"]
p = hm.calibration["parameters"]
endo = hm.model.endo_grid
assert endo.n_nodes == args.points, (endo.n_nodes, args.points)

# ---- R2's one change
if args.route == "R2":
    lo, hi = float(endo.min[0]), float(endo.max[0])
    pop_grid = UniformCartesianGrid(min=[lo], max=[hi], n=[args.pop_points])

    def equilibrium_linear(hmodel, m0, S0=None, X0=None, p=None, dr0=None, grids=None, verbose=False,
                           return_equilibrium=True):
        """dolark.equilibrium.equilibrium (equilibrium.py:88-135) with interp_method="linear" in its two
        solver calls and, unless given, the population's uniform grid."""
        if p is None:
            p = hmodel.calibration["parameters"]
        q0 = hmodel.projection(m0, X0, p) if S0 is None else hmodel.projection(m0, S0, X0, p)
        dp = deq.inject_process(q0, hmodel.model.exogenous)
        sol = time_iteration(hmodel.model, dr0=dr0, dprocess=dp, maxit=10, verbose=verbose,
                             interp_method="linear")
        sol = improved_time_iteration(hmodel.model, dr0=sol.dr, dprocess=dp, verbose=verbose,
                                      interp_method="linear")
        dr = sol.dr
        if grids is None:
            grids = (dr.exo_grid, pop_grid)
        exg, edg = grids
        Π0, μ0 = ergodic_distribution(hmodel.model, dr, exg, edg, dp)
        s = edg.nodes
        nn = 1 if exg.n_nodes == 0 else exg.n_nodes
        μμ0 = μ0.data[None, :] if exg.n_nodes == 0 else μ0.data
        xx0 = np.concatenate([e[None, :, :] for e in [dr(i, s) for i in range(nn)]], axis=0)
        res = hmodel.𝒜(grids, m0, μμ0, xx0, X0, m0, X0, p, S0=S0, S1=S0)
        if return_equilibrium:
            return (res, sol, μ0, Π0)
        return res

    deq.equilibrium = equilibrium_linear  # find_steady_state's closure looks the name up here
    starting_kwargs = dict(interp_method="linear")
else:
    starting_kwargs = {}


def distribution_stats(mu, dr, nodes):
    """Statistics of DolARK's stationary distribution mu (n_m x N) over beginning-of-period assets at the
    grid's nodes, and of the rule dr's end-of-period assets i at those nodes."""
    mu = np.asarray(mu)
    a = nodes[:, 0]
    i = np.concatenate([dr(j, nodes)[None, :, 0] for j in range(mu.shape[0])], axis=0)
    w = mu.sum(axis=0)
    mean = float((w * a).sum())
    population = np.concatenate(([0.0], np.cumsum(w))) / w.sum()
    wealth = np.concatenate(([0.0], np.cumsum(w * a))) / (w * a).sum()
    gini = float(1.0 - np.sum(np.diff(population) * (wealth[1:] + wealth[:-1])))
    top1 = float(1.0 - np.interp(0.99, population, wealth))
    return {
        "total_mass": float(mu.sum()),
        "most_negative_mass": float(mu.min()),
        "mean_assets": mean,
        "gini": gini,
        "share_of_richest_1pc": top1,
        "share_choosing_i_at_or_below": {f"{t:g}": float(mu[i <= t].sum()) for t in THRESHOLDS},
        "mass_at_bottom_node": float(w[0]),
        "mass_at_top_node": float(w[-1]),
    }


result = {
    "route": args.route,
    "task": args.task,
    "cell": args.cell,
    "rule_points": args.points,
    "population_points": args.pop_points if args.route == "R2" else args.points,
    "model_file": os.path.basename(model_file),
    "source_model_file": os.path.basename(source),
    "fixed_prices": {k: cell[k] for k in ("interest_rate", "capital", "wage", "labor_supply")},
    "seconds_import": t_imported - t_start,
}

t0 = time.time()
if args.start == "time_iteration":
    starting_kwargs["method"] = "time_iteration"
dr0 = hm.get_starting_rule(verbose=False, **starting_kwargs)
result["start"] = args.start
result["seconds_starting_rule"] = time.time() - t0
result["starting_rule_finite"] = bool(
    all(np.all(np.isfinite(dr0(j, endo.nodes))) for j in range(max(dr0.exo_grid.n_nodes, 1)))
)

if args.task == "fixed":
    K = cell["capital"]
    t0 = time.time()
    res, sol, mu, Pi = deq.equilibrium(hm, m0, X0=np.array([K]), dr0=dr0, return_equilibrium=True)
    result["seconds_equilibrium"] = time.time() - t0
    q = hm.projection(m0, np.array([K]), p)
    nodes = (pop_grid if args.route == "R2" else endo).nodes
    result.update(
        K=K, r=float(q[0]), w=float(q[1]), residual_mean_assets_minus_K=float(np.ravel(res)[0]),
        iti_iterations=int(sol.N), iti_residual=float(sol.f_x), iti_converged=bool(sol.x_converged),
        distribution=distribution_stats(mu.data, sol.dr, nodes),
    )
else:
    fun, X0 = deq.find_steady_state(hm, dr0=dr0, verbose=False, return_fun=True)
    t0 = time.time()
    solution = scipy.optimize.root(fun, x0=X0)
    result["seconds_root"] = time.time() - t0
    K = float(solution.x[0])
    t0 = time.time()
    res, sol, mu, Pi = deq.equilibrium(hm, m0, X0=solution.x, p=p, dr0=dr0, return_equilibrium=True)
    result["seconds_final_equilibrium"] = time.time() - t0
    q = hm.projection(m0, solution.x, p)
    nodes = (pop_grid if args.route == "R2" else endo).nodes
    result.update(
        root_success=bool(solution.success), root_message=str(solution.message), root_evaluations=int(solution.nfev),
        K=K, r=float(q[0]), w=float(q[1]), residual_mean_assets_minus_K=float(np.ravel(res)[0]),
        iti_iterations=int(sol.N), iti_residual=float(sol.f_x), iti_converged=bool(sol.x_converged),
        distribution=distribution_stats(mu.data, sol.dr, nodes),
    )

result["seconds_total"] = time.time() - t_start
result["peak_memory_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
with open(args.out, "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps({k: result[k] for k in ("route", "task", "cell", "rule_points", "K", "r", "seconds_total", "peak_memory_gb")}))
