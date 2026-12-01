"""Propose and encode closed exchanges from several near-optimal assignments."""

from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

from anchor_study import assign
from cycle_gate import cycles
from cycle_risk_features import _edge_signatures
from cycle_risk_study import COV, VOTES
from cycle_temporal import temporal_features
from fused_tracking_study import CUE_NAMES
from fusion_cycle_features import (COST_STATS, RELIABILITY_NAMES, _in_reference_frame,
                                   _local_evidence, _query_paths)
from joint_ring_features import augment_packet
from mhd_neighbor_gate import FEATURE_NAMES, anchor_features
from strong_cycle import _standardize


LEGACY = ("affine", "long", "covariance")
FAMILIES = (COV, "innovation_previous_graph_full", "neural_recorded")
SHORT_EXCHANGE = 8
FORCED_ASSIGNMENT = 16
GRAPH_PROPOSAL = 32
EDGE_RANK_NAMES = tuple(f"forced/{name}/{stat}" for name in FAMILIES
                        for stat in ("old_cost", "new_cost", "old_rank", "new_rank"))


def forced_cost(cost):
    """Return exact marginal assignment cost of requiring each edge.

    Starting from an optimal assignment, every forced edge belongs to an
    alternating cycle. Its minimum excess cost is the edge's reduced cost
    plus the shortest directed path back to its old owner. Optimality ensures
    there are no negative directed cycles, but individual arcs can be negative.
    """
    cost = np.asarray(cost, dtype=float)
    n = len(cost)
    rows = np.arange(n)
    optimum = linear_sum_assignment(cost)[1]
    arcs = cost[:, optimum] - cost[rows, optimum][:, None]
    distance = arcs.copy()
    for row in rows:
        distance = np.minimum(distance, distance[:, row, None] + distance[None, row, :])
    forced = np.empty((n, n), dtype=float)
    forced[:, optimum] = np.maximum(arcs + distance.T, 0.)
    forced[rows, optimum] = 0.
    return forced


def _key(rows, assignment):
    rows = tuple(sorted(map(int, rows)))
    return rows, tuple(map(int, assignment[list(rows)]))


def _short_exchanges(graph, allowed):
    # Index columns by their current owner, so an old-row cycle is exactly
    # an alternating cycle in the matching. The smallest row fixes rotation.
    links = allowed[:, graph].copy()
    np.fill_diagonal(links, False)
    successors = [np.flatnonzero(destinations) for destinations in links]
    for a, destinations in enumerate(successors):
        for b in destinations[destinations > a]:
            if links[b, a]:
                yield (a, int(b)), (int(graph[b]), int(graph[a]))
            for c in successors[b]:
                if c > a and links[c, a]:
                    orbit = ((a, b), (b, c), (c, a))
                    by_row = sorted(orbit)
                    yield tuple(int(i) for i, _ in by_row), tuple(int(graph[j]) for _, j in by_row)


def propose_window(graph, full, costs, *, width=8, max_extra=32):
    """Return sorted unique rings, provenance bits and label-free edge evidence."""
    n = len(graph)
    limits = (min(width, n), min(2, n), min(2, n))
    rows = np.arange(n)
    routes = {}
    allowed = np.zeros((n, n), dtype=bool)
    allowed[rows, graph] = True
    for bit, name in enumerate(LEGACY):
        value = full[name]
        allowed[rows, value] = True
        for ring in cycles(graph, value):
            key = _key(ring, value)
            routes[key] = routes.get(key, 0) | (1 << bit)

    # The edge-level temporal message-passing graph also supplies its own
    # complete proposal. G includes an earlier subsequent correction stage,
    # so referring back to this endpoint graph can recover edges discarded
    # by that stage. These rings are retained even if covariance disagrees.
    direct_graph = linear_sum_assignment(costs["neural_recorded"])[1]
    allowed[rows, direct_graph] = True
    for ring in cycles(graph, direct_graph):
        key = _key(ring, direct_graph)
        routes[key] = routes.get(key, 0) | GRAPH_PROPOSAL

    # The full union is also available as a truth-only ceiling after scoring.
    forced = np.stack([forced_cost(costs[name]) for name in FAMILIES])
    ranking = np.argsort(forced, axis=2, kind="stable")
    rank = np.argsort(ranking, axis=2)
    for order, limit in zip(ranking, limits):
        allowed[rows[:, None], order[:, :limit]] = True
    unit = np.maximum(np.median(forced, axis=(1, 2)), 1e-9)
    normalized = forced / unit[:, None, None]
    # Keep positive-scale raw costs for edge/ring comparisons. Each contrast
    # includes a complete alternating cycle, so row/column potentials cancel.
    raw = np.stack([costs[name] for name in FAMILIES]) / unit[:, None, None]
    legacy = set(routes)
    alternatives = {}

    def add(key, bit):
        if key in legacy:
            routes[key] |= bit
        else:
            alternatives[key] = alternatives.get(key, 0) | bit

    for ring in _short_exchanges(graph, allowed):
        add(ring, SHORT_EXCHANGE)

    # Nearby covariance optima contribute exchanges beyond length three,
    # sometimes touching edges from two existing rings. Pursue alternatives
    # to the covariance optimum only when a row/column is disputed by G and
    # a physics/graph family, as well as local competitors with small excess.
    if max_extra:
        disrupted = np.any(np.stack([full[name] != graph for name in LEGACY]), axis=0)
        covariance = costs[COV]
        for row, col in zip(*np.where(allowed)):
            if col == full["covariance"][row]:
                continue
            # For unchanged rows, pursue only very close competitors. All
            # top-width edges remain available to the short-cycle enumerator.
            if (not disrupted[row] and rank[0, row, col] > 2):
                continue
            if rank[0, row, col] >= limits[0]:
                continue
            restricted = covariance.copy()
            restricted[row] = np.inf
            restricted[row, col] = covariance[row, col]
            matching = linear_sum_assignment(restricted)[1]
            for ring in cycles(graph, matching):
                if row in ring:
                    add(_key(ring, matching), FORCED_ASSIGNMENT)
                    break

    def priority(key):
        source, alternative = map(np.asarray, key)
        current = graph[source]
        size = len(source)
        mean_loss = (raw[:, source, alternative] - raw[:, source, current]).mean(axis=1)
        new_cost = normalized[:, source, alternative]
        old_cost = normalized[:, source, current]
        # Keep globally near alternatives and methods which favor the exchange
        # relative to G. A modest size cost prevents a long undifferentiated
        # disagreement from excluding low-risk short exchanges.
        return float(np.min(mean_loss) + .15 * np.min(new_cost.max(axis=1))
                     + .10 * np.median((new_cost-old_cost).mean(axis=1)) + .015*(size-2))

    order = sorted(alternatives, key=lambda key: (priority(key), key))
    # Preserve some proposals from each route if the two pools have very
    # unequal sizes. A cycle generated both ways counts once.
    long_quota = max_extra // 4
    chosen = set([key for key in order if len(key[0]) >= 4][:long_quota])
    for key in order:
        if len(chosen) >= max_extra:
            break
        chosen.add(key)
    for key in chosen:
        routes[key] = alternatives[key]
    keys = sorted(routes)
    for source, destination in keys:
        allowed[np.asarray(source), np.asarray(destination)] = True
    return keys, np.asarray([routes[key] for key in keys], dtype=np.uint8), allowed, normalized, rank


def _features(case, window, raw, votes, graph, keys, route):
    """Extract inherited pair, temporal and neighbour reliability descriptors."""
    old = case.old[window]
    new = case.new[window]
    duration = int(case.gap[window]) + 1
    reference = case.anchors[window, :, :duration+1]
    matrices = np.stack([_standardize(raw[key]) for key in sorted(raw)])
    rows = np.asarray([r for left, _ in keys for r in left], dtype=int)
    cols = np.asarray([c for _, right in keys for c in right], dtype=int)
    starts = np.r_[0, np.cumsum([len(r) for r, _ in keys], dtype=int)]
    edge, edge_names = _edge_signatures(rows, cols, graph, raw, votes)
    names = ("log_gap", "log_cycle_size", "from_affine", "from_long", "from_covariance",
             *(name + "/" + stat for name in sorted(raw) for stat in COST_STATS),
             *(f"cycle_edge/{name}/{stat}" for name in edge_names
               for stat in ("mean", "minimum", "sd")))
    reliability = np.empty((len(keys),len(RELIABILITY_NAMES)), dtype=np.float32)
    context = np.empty((len(keys),len(names)), dtype=np.float32)
    if not keys:
        return context, edge, np.empty((0,9,21), dtype=np.float32), reliability, names, edge_names

    old, new, refs = _in_reference_frame(old, new, reference, duration)
    tracks = SimpleNamespace(old=old[None],new=new[None],anchors=refs[None],
                             gap=np.asarray([duration-1]))
    sequence = temporal_features(tracks, 0, {"base":graph,"cycles":keys}, "recorded")
    pairs = sorted(set(zip(rows, cols)) | set(zip(rows, graph[rows])))
    lookup = {pair:i for i,pair in enumerate(pairs)}
    a, b = np.asarray(pairs).T
    local = _local_evidence(refs, _query_paths(old, new, duration, a, b), "recorded")
    reliability[:, :len(FEATURE_NAMES)] = anchor_features(reference, duration, "recorded")
    for i, (source, destination) in enumerate(keys):
        rr, cc = map(np.asarray, (source, destination))
        goals = graph[rr]
        alternative = matrices[:, rr, cc]
        gain = matrices[:, rr, goals] - alternative
        cost = np.stack((gain.mean(1), np.abs(gain).mean(1), gain.min(1),
                         (gain>0).mean(1), alternative.mean(1)),axis=1)
        e = edge[starts[i]:starts[i+1]]
        agg = np.stack((e.mean(0), e.min(0), e.std(0)), axis=1)
        context[i] = np.r_[np.log1p(duration-1), np.log(len(rr)),
                           bool(route[i]&1), bool(route[i]&2), bool(route[i]&4),
                           cost.ravel(), agg.ravel()]
        before = local[[lookup[pair] for pair in zip(rr, goals)]]
        after = local[[lookup[pair] for pair in zip(rr, cc)]]
        reliability[i, len(FEATURE_NAMES):] = np.stack((before.mean(0), after.mean(0),
                                                       (after-before).std(0)),axis=1).ravel()
    return context, edge, sequence, reliability, names, edge_names


def data_packet(cases, kin, stack, graph, *, width=8, max_extra=32):
    """Return ring features compatible with the whole-ring damage model.

    Bits 1, 2 and 4 preserve the A, L and C routes. Bits 8, 16 and 32 mark
    short, forced-assignment and direct temporal graph proposals.
    The edge-union mask is available for an oracle after predictions are made.
    """
    full = {key:assign(kin[name]) for key, name in VOTES.items()}
    signals = {name:kin[name] for name in CUE_NAMES}
    signals["prior_neural_edge_cost"] = stack["neural_recorded"]
    channels = {FAMILIES[0]:kin[FAMILIES[0]], FAMILIES[1]:kin[FAMILIES[1]],
                FAMILIES[2]:stack[FAMILIES[2]]}
    contexts, edges, sequences, reliability, route, keys = [], [], [], [], [], []
    window_offset, masks, ranks = [0], [], []
    for i,value in enumerate(graph):
        costs = {name:v[i] for name,v in channels.items()}
        votes = {name:v[i] for name,v in full.items()}
        rings, bits, allowed, normalized, rank = propose_window(value, votes, costs,
                                                                width=width,max_extra=max_extra)
        x, e, seq, rel, x_names, edge_names = _features(cases, i, {k:v[i] for k,v in signals.items()},
                                                        votes, value, rings, bits)
        rr = np.asarray([r for rows,_ in rings for r in rows], dtype=int)
        cc = np.asarray([c for _,cols in rings for c in cols], dtype=int)
        original = value[rr]
        stats = np.stack((np.log1p(normalized[:, rr, original]), np.log1p(normalized[:, rr, cc]),
                          rank[:, rr, original]/len(value), rank[:, rr, cc]/len(value)),axis=2)
        ranks.append(stats.transpose(1,0,2).reshape(len(rr),len(EDGE_RANK_NAMES)))
        contexts.append(x)
        edges.append(e)
        sequences.append(seq)
        reliability.append(rel)
        keys.extend(rings)
        route.extend(bits)
        masks.append(allowed)
        window_offset.append(len(keys))
    packet = {"graph":graph,"affine":full["affine"],"long":full["long"],
              "covariance":full["covariance"],"fixed_kinematic":full["frozen_mix"],
              "window_offset":np.asarray(window_offset),"allowed_edges":np.stack(masks),
              "edge_offset":np.r_[0,np.cumsum([len(r) for r,_ in keys],dtype=int)],
              "cycle_rows":np.asarray([r for rows,_ in keys for r in rows],dtype=np.int16),
              "cycle_cols":np.asarray([c for _,cols in keys for c in cols],dtype=np.int16),
              "route_code":np.asarray(route,dtype=np.uint8),"block":cases.block,
              "gap":cases.gap,"start":cases.start,"x_names":np.asarray(x_names),
              "edge_names":np.asarray(edge_names),"reliability_names":np.asarray(RELIABILITY_NAMES),
              "x":np.concatenate(contexts),"edge":np.concatenate(edges),
              "sequence":np.concatenate(sequences),"reliability":np.concatenate(reliability)}
    packet = augment_packet(packet, cases, kin)
    packet["edge"] = np.column_stack((packet["edge"], np.concatenate(ranks).astype(np.float32)))
    packet["edge_names"] = np.r_[packet["edge_names"], EDGE_RANK_NAMES]
    packet["x"] = np.column_stack((packet["x"], (packet["route_code"] & SHORT_EXCHANGE) !=0,
                                    (packet["route_code"] & FORCED_ASSIGNMENT) !=0,
                                    (packet["route_code"] & GRAPH_PROPOSAL) !=0))
    packet["x_names"] = np.r_[packet["x_names"], ["route/short_exchange", "route/forced_assignment",
                                                "route/direct_temporal_graph"]]
    return packet


def edge_oracle(packet, truth, *, protect=True):
    """Exact truth-only edge-mask matching ceiling, optionally preserving G."""
    results = []
    for allowed, graph, target in zip(packet["allowed_edges"],packet["graph"],truth):
        rows = np.arange(len(graph))
        mask = allowed.copy()
        if protect:
            keep = graph == target
            mask[keep] = False
            mask[rows[keep],target[keep]] = True
        cost = np.where(mask,0.,np.inf)
        cost[rows,target] -= 1.
        results.append(linear_sum_assignment(cost)[1])
    return np.stack(results)
