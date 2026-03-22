"""
HiGHS solver configuration. This file is modified by the agent.
"""

CONFIG = {
    # Presolve
    "presolve": "on",

    # LP solver
    "solver": "simplex",        # "simplex" or "ipm"
    "simplex_strategy": 1,      # 0=choose, 1=dual, 4=primal
    # Hypothesis: skip scaling overhead for small LPs
    "simplex_scale_strategy": 0,  # 0=off, 1=choose, 2=equilibration, 3=forced equilibration, 4=max value 0, 5=max value 1

    # Hypothesis: Dantzig pricing — minimal per-iteration cost for small LPs
    "simplex_dual_edge_weight_strategy": 1,  # 1=dantzig

    # IPM (if solver="ipm")
    "run_crossover": "on",

    # Hypothesis: disable DSE checks since we use Dantzig pricing
    "less_infeasible_DSE_check": False,
    "less_infeasible_DSE_choose_row": False,

    # Hypothesis: single thread avoids overhead for small LPs
    "threads": 1,               # 0 = auto
    # Hypothesis: limit simplex concurrency to 1 to avoid internal overhead
    "simplex_max_concurrency": 1,
}


def apply_config(h):
    """Apply CONFIG dict to a highspy.Highs() instance."""
    for key, value in CONFIG.items():
        h.setOptionValue(key, value)
    return h
