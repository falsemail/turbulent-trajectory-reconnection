"""Multi-proposal assignment cycles with invariant evidence and disjoint selection."""

from functools import lru_cache

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

from cycle_gate import cycles


def _matrix(cost, n=None):
    value = np.asarray(cost, dtype=float)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or not value.size:
        raise ValueError("Costs must be nonempty square assignment matrices")
    if n is not None and value.shape != (n, n):
        raise ValueError("All candidate and cue costs must use identical rows and columns")
    if not np.isfinite(value).all():
        raise ValueError("Costs must be finite")
    return value


def _standardize(cost):
    # Row/column potentials cancel over full assignments. Remove them before
    # describing individual edges so they cannot change a cycle feature.
    centered = cost - cost.mean(axis=1, keepdims=True)
    centered -= centered.mean(axis=0, keepdims=True)
    unit = np.mean(np.abs(centered))
    return centered / unit if unit > 0 else np.zeros_like(centered)


def _key(rows, assignment):
    rows = tuple(sorted(int(i) for i in rows))
    return rows, tuple(int(assignment[i]) for i in rows)


def kinematic_alternatives(base_cost, base=None, *, max_swaps=4, max_exclusions=2):
    """Low-penalty swaps and exact one-edge exclusions near the base optimum.

    Exclusions target distinct rows with the smallest best swap penalties.
    Each forbidden-edge solution is optimal subject to that one exclusion.
    This proposal set is a bounded neighborhood, not a k-best enumeration.
    """
    cost = _matrix(base_cost)
    n = len(cost)
    if n < 2:
        return []
    base = linear_sum_assignment(cost)[1] if base is None else base
    rows = np.arange(n)
    change = cost[:, base] - cost[rows, base][:, None]
    penalty = change + change.T
    np.fill_diagonal(penalty, np.inf)
    i, j = np.triu_indices(n, 1)
    order = np.lexsort((j, i, penalty[i, j]))
    routes = []
    for idx in order[:max_swaps]:
        left, right = int(i[idx]), int(j[idx])
        routes.append(("swap", ((left, right), (int(base[right]), int(base[left])))))
    for row in np.argsort(penalty.min(axis=1), kind="stable")[:max_exclusions]:
        restricted = cost.copy()
        restricted[row, base[row]] = np.inf
        proposal = linear_sum_assignment(restricted)[1]
        # An exclusion can trigger longer cycles missed by two-row swaps.
        for orbit in cycles(base, proposal):
            routes.append(("exclusion", _key(orbit, proposal)))
    return routes


def make_window(base_cost, proposals, cues, gap, *, max_swaps=4, max_exclusions=2):
    """Enumerate unique base-relative cycles, and compute label-free cycle features.

    proposals and cues map names to pair matrices. Lower entries favor a pair.
    Every proposal contributes one complete Hungarian assignment. Cue matrices
    affect features only. The joined dictionary schema must match for fitting
    and inference. All ties follow the frozen row/column ordering.
    """
    if max_swaps < 0 or max_exclusions < 0:
        raise ValueError("Proposal limits must be nonnegative")
    raw = _matrix(base_cost)
    base = linear_sum_assignment(raw)[1]
    methods = {"base": _standardize(raw)}
    routes = {}
    proposal_names = sorted(proposals)
    for name in proposal_names:
        matrix = _matrix(proposals[name], len(raw))
        methods["proposal/" + name] = _standardize(matrix)
        proposal = linear_sum_assignment(matrix)[1]
        for orbit in cycles(base, proposal):
            key = _key(orbit, proposal)
            routes.setdefault(key, set()).add("proposal/" + name)
    for name in sorted(cues):
        methods["cue/" + name] = _standardize(_matrix(cues[name], len(raw)))
    for name, key in kinematic_alternatives(raw, base, max_swaps=max_swaps, max_exclusions=max_exclusions):
        routes.setdefault(key, set()).add(name)
    names = ["log_gap", "log_cycle_size", "fraction_of_proposals", "from_swap", "from_exclusion"]
    names.extend("route/" + name for name in proposal_names)
    summaries = ("mean_gain", "mean_absolute_edge_change", "least_favored_edge",
                 "fraction_edges_favoring_change", "mean_candidate_cost")
    for name in methods:
        names.extend(name + "/" + label for label in summaries)
    keys = sorted(routes)
    features = []
    channels = np.stack(list(methods.values()))
    for key in keys:
        rows, columns = (np.asarray(v) for v in key)
        support = [("proposal/" + name in routes[key]) for name in proposal_names]
        row = [np.log1p(gap), np.log(len(rows)), sum(support) / max(1, len(support)),
               "swap" in routes[key], "exclusion" in routes[key], *support]
        proposed = channels[:, rows, columns]
        difference = channels[:, rows, base[rows]] - proposed
        signals = np.stack((difference.mean(axis=1), np.abs(difference).mean(axis=1),
                            difference.min(axis=1), (difference > 0).mean(axis=1),
                            proposed.mean(axis=1)), axis=1)
        row.extend(signals.ravel())
        features.append(row)
    return {"base": base, "cycles": keys, "sources": [sorted(routes[k]) for k in keys],
            "x": np.asarray(features, dtype=float).reshape(-1, len(names)), "names": tuple(names)}


def cycle_targets(window, truth):
    """Net change in correct identities if each individual cycle were accepted."""
    truth = np.asarray(truth)
    if truth.shape != window["base"].shape:
        raise ValueError("Truth must have one column identity per row")
    return np.asarray([np.sum(np.asarray(cols) == truth[list(rows)])
                       - np.sum(window["base"][list(rows)] == truth[list(rows)])
                       for rows, cols in window["cycles"]], dtype=int)


def _components(candidates, nrows):
    by_row = [[] for _ in range(nrows)]
    for i, (rows, _) in enumerate(candidates):
        for row in rows:
            by_row[row].append(i)
    conflict = []
    for rows, _ in candidates:
        conflict.append(set().union(*(by_row[row] for row in rows)))
    pending = set(range(len(candidates)))
    while pending:
        group, todo = set(), [min(pending)]
        while todo:
            i = todo.pop()
            if i not in pending:
                continue
            pending.remove(i)
            group.add(i)
            todo.extend(conflict[i] & pending)
        yield sorted(group)


def _small_pack(matrix, score):
    """Exact ordered maximum-weight independent set on a small conflict group."""
    conflict = (matrix.T @ matrix) > 0
    masks = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in conflict]
    @lru_cache(maxsize=None)
    def solve(remaining):
        if remaining == 0:
            return 0, 0
        first = remaining & -remaining
        i = first.bit_length() - 1
        without, other = solve(remaining ^ first)
        with_score, selected = solve(remaining & ~masks[i])
        with_score += int(score[i])
        # On a tied primary objective prefer the first canonical cycle.
        return (with_score, selected | first) if with_score >= without else (without, other)
    _, selected = solve((1 << len(score)) - 1)
    return np.asarray([bool(selected & (1 << i)) for i in range(len(score))])


def _milp_pack(matrix, score, node_limit):
    """First maximize integer gain, then resolve ties in fixed lexical groups."""
    n = len(score)
    constraints = [LinearConstraint(matrix, 0, 1)]
    lower, upper = np.zeros(n), np.ones(n)
    options = {"mip_rel_gap": 0}
    if node_limit is not None:
        options["node_limit"] = node_limit
    def opt(objective):
        return milp(-np.asarray(objective, dtype=float), integrality=np.ones(n),
                    bounds=Bounds(lower, upper), constraints=constraints, options=options)
    first = opt(score)
    if not first.success:
        return None
    optimum = int(np.rint(first.x) @ score)
    constraints.append(LinearConstraint(score[None, :], optimum, optimum))
    # Successive binary-packed subobjectives avoid order-dependent solver
    # choices and the floating-point overflow of a single 2^n objective.
    for start in range(0, n, 16):
        stop = min(start + 16, n)
        objective = np.zeros(n)
        objective[start:stop] = 2 ** np.arange(stop - start - 1, -1, -1)
        trial = opt(objective)
        if not trial.success:
            return None
        lower[start:stop] = np.rint(trial.x[start:stop])
        upper[start:stop] = lower[start:stop]
    return lower.astype(bool)


def apply_window(window, scores, threshold=0.0, *, exact=False, node_limit=128,
                 return_info=False):
    """Select positive-gain cycles that do not reuse any base row or column.

    Expected gains use a fixed 1e-6 resolution; oracle integer counts are
    exact. Up to 16 conflicting proposals use exact dynamic programming. Larger
    groups use integer programming with a deterministic node budget per solve.
    Reaching that budget triggers deterministic score-ordered greedy packing
    for that group. exact=True removes the budget and requires a proven optimum.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(window["cycles"]),) or not np.isfinite(scores).all():
        raise ValueError("One finite score is required for each candidate cycle")
    if node_limit is not None and node_limit < 1:
        raise ValueError("node_limit must be positive or None")
    eligible = np.flatnonzero(scores > max(0, threshold))
    candidates = [window["cycles"][i] for i in eligible]
    selected = np.zeros(len(scores), dtype=bool)
    info = {"conflict_components": 0, "milp_components": 0, "greedy_fallbacks": 0}
    for group in _components(candidates, len(window["base"])):
        info["conflict_components"] += 1
        idx = eligible[group]
        if len(idx) == 1:
            selected[idx] = True
            continue
        used = sorted(set().union(*(candidates[i][0] for i in group)))
        lookup = {row: j for j, row in enumerate(used)}
        incidence = np.zeros((len(used), len(group)))
        for j, i in enumerate(group):
            incidence[[lookup[row] for row in candidates[i][0]], j] = 1
        raw = scores[idx]
        # Preserve exact integer oracle weights, and put regression output
        # onto a fixed integer grid for numerically reliable tie constraints.
        value = (raw if np.equal(raw, np.rint(raw)).all()
                 else np.maximum(1, np.rint(1e6 * raw))).astype(np.int64)
        if len(idx) <= 16:
            take = _small_pack(incidence, value)
        else:
            info["milp_components"] += 1
            take = _milp_pack(incidence, value, None if exact else node_limit)
            if take is None:
                if exact:
                    raise RuntimeError("A proven exact packing optimum is required")
                info["greedy_fallbacks"] += 1
                take = np.zeros(len(idx), dtype=bool)
                occupied = np.zeros(len(used), dtype=bool)
                for j in np.argsort(-value, kind="stable"):
                    request = incidence[:, j].astype(bool)
                    if not (occupied & request).any():
                        take[j] = True
                        occupied |= request
        selected[idx[take]] = True
    prediction = window["base"].copy()
    for i in np.flatnonzero(selected):
        rows, cols = window["cycles"][i]
        prediction[list(rows)] = cols
    if not np.array_equal(np.sort(prediction), np.arange(len(prediction))):
        raise RuntimeError("Selected cycles did not preserve the complete assignment")
    return (prediction, selected, info) if return_info else (prediction, selected)
