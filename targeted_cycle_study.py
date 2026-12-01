"""Cross-fit a physical ring-risk correction, then evaluate new flow sources."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from anchor_study import COMMON, assign, classical, digest
import cycle_risk_study as early
import expanded_cycle_study as expanded
from expanded_rank_model import ensemble, fit, predict
from expanded_ring_proposals import data_packet
import fused_tracking_study as fusion
from joint_cycle_model import Forecast, GAIN_FLOOR, ensemble as prior_ensemble, scores as original_scores
import joint_cycle_study as joint
from joint_ring_features import augment_packet
from mechanism_study import physics, read, read_arrays, save
from strong_cycle_study import pack as build_costs
import targeted_ring_risk as recalibrate

ROOT = Path("runs/targeted-ring-risk")
REGISTRY = Path("targeted_holdouts.json")
OUTER = ("targeted", "targeted_mean", "forecast_only", "raw_same_rule", "expanded_mean",
         "expanded_strict", "previous_joint", "earlier_risk")
CONTROLS = ("expanded_mean", "forecast_only", "raw_same_rule")
STUDY_CODE = ("targeted_cycle_study.py", "targeted_ring_risk.py",
              "summarize_targeted_cycle.py", "simulate_stress_reserves.py", str(REGISTRY))


def apply(packet, value):
    return fusion.apply(packet, value, GAIN_FLOOR, exact=True)


def dev_names(lock):
    width = lock["width"]
    training = sorted(read(expanded.ROOT / "fit_manifest.json")["sources"])
    opened = read(expanded.ROOT / "status.json")["evaluated"]
    return width, training, opened


def stored_ensemble(lock, kind="full"):
    return [torch.load(expanded.ROOT / f"{kind}_{s}.pt", map_location="cpu", weights_only=False)
            for s in lock["seeds"]]


def cache_prediction(name, forecast, source, origin):
    target = ROOT / "development" / name
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / "forecast.npz", harm=forecast.harm,
                       repairs=forecast.repairs)
    save(target / "forecast_manifest.json", {"source": str(source), "packet": digest(source),
        "sha256": digest(target / "forecast.npz"), "origin": origin})


def oof_fold(index, width, held, training, lock):
    torch.set_num_threads(1)
    source_dir = expanded.ROOT / f"development_{width}"
    retained = [read_arrays(source_dir / n / "packet.npz") for n in training if n not in held]
    seed, epoch = lock["seeds"][0], lock["epochs"]
    state = fit(retained, (epoch,), seed)[epoch]
    del retained
    for name in held:
        source = source_dir / name / "packet.npz"
        cache_prediction(name, predict(state, read_arrays(source)), source,
                         {"field_held_out_for_backbone": True, "fold": index, "seed": seed})
    print("Backbone fold", index, held, flush=True)


def opened_packets(lock, fields):
    states = stored_ensemble(lock)
    for name in fields:
        folder = ROOT / "development" / name
        if (folder / "forecast_manifest.json").exists():
            continue
        cfg = lock["registry"][name]
        case, _ = fusion.prospective_cases(cfg, {**lock, "seed": cfg["seed"]})
        historical = expanded.ROOT / "holdout" / name
        kin, stack = fusion.load_pack(historical / "pair_costs.npz")
        with np.load(historical / "assignments.npz") as a:
            truth = a["truth"]
            assert np.array_equal(case.target, truth)
            candidates = sorted(k for k in a if k.startswith("kin__"))
            best = a[max(candidates, key=lambda k: int((a[k] == truth).sum()))]
            packet = data_packet(case, kin, stack, a["graph"], width=lock["width"],
                                 max_extra=lock["max_extra"])
        forecast = ensemble(states, packet)
        packet.update(truth=truth, calibration_best=best, edge_labels=early.edge_truth(packet, truth))
        fusion.write_packet(folder, packet, {"previous_input": digest(historical / "packet.npz")})
        cache_prediction(name, forecast, folder / "packet.npz",
                         {"field_held_out_for_backbone": True, "prior_prospective_sources": True,
                          "seeds": lock["seeds"]})
        print("Preserved prior prospective forecasts", name, flush=True)


def prepare(workers):
    lock = expanded.verify_lock()
    width, training, previous_external = dev_names(lock)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(oof_fold, j, width, held, training, lock)
                for j, held in enumerate(early.folds(training))
                if not all((ROOT / "development" / n / "forecast_manifest.json").exists() for n in held)]
        for job in jobs:
            job.result()
    assert all((ROOT / "development" / n / "forecast_manifest.json").exists() for n in training)
    opened_packets(lock, previous_external)


def policy(harm, tail=0., p_any=1.01, p_multi=1.01):
    return {"harm": harm, "tail": tail, "harm_probability": p_any, "multi_probability": p_multi}


TRIALS = (
    (False, policy(1.)), (False, policy(1.4, .25)), (False, policy(1.8, .55)),
    (True, policy(1.1)), (True, policy(1.45, .35)), (True, policy(1.85, .60)),
    (True, policy(1.45, .30, .42, .16)), (True, policy(1.9, .70, .27, .11)),
    (True, policy(2., 1.2, .16, .07)),
)
DEV_KEYS = ("graph", "truth", "calibration_best", "block", "gap", "cycle_rows", "cycle_cols", "route_code",
            "window_offset", "edge_offset", "edge_labels", "x", "edge", "reliability",
            "x_names", "edge_names", "reliability_names")


def development():
    lock = expanded.verify_lock()
    _, training, opening = dev_names(lock)
    records, checks = {}, {}
    for name in sorted([*training, *opening]):
        folder = ROOT / "development" / name
        info = read(folder / "forecast_manifest.json")
        packet = Path(info["source"])
        saved = folder / "forecast.npz"
        if digest(packet) != info["packet"] or digest(saved) != info["sha256"]:
            raise ValueError("Cross-fitted inputs changed")
        with np.load(packet) as data:
            p = {key: data[key] for key in DEV_KEYS}
        with np.load(saved) as data:
            f = Forecast(data["harm"], data["repairs"], np.empty((0, 2), dtype=np.float32))
        records[name] = (p, f)
        checks[name] = info
    assert len(records) == 31
    return records, checks


def geometry(name):
    return "rectangular" if name.startswith(("well_shear", "local_shear")) else "cube"


def objectives(by_field):
    def collect(names):
        rows = [by_field[n] for n in names]
        return float(np.mean([b["best"]["net"] / b["best"]["targets"] for b in rows])), float(np.mean(
            [min(0., min(x["net"] / x["targets"] for x in b["best"]["blocks"])) for b in rows])), float(np.mean(
            [b["graph"]["introduced"] / b["graph"]["targets"] for b in rows]))
    shear = [n for n in by_field if geometry(n) == "rectangular"]
    mhd = [n for n in by_field if n.startswith(("well_mhd", "local_mhd")) or n == "mhd"]
    score = collect(shear)
    cube = collect(mhd)
    both = sum(by_field[n]["graph"]["introduced"] == 0 and by_field[n]["best"]["net"] > 0 and
               all(b["net"] >= 0 for b in by_field[n]["best"]["blocks"]) for n in shear)
    return {"shear_score": score[0] + .35 * score[1] - 3.0 * score[2],
            "mhd_score": cube[0] + .50 * cube[1] - .35 * cube[2],
            "shear_fields_strictly_passed": both, "shear_graph_damage_rate": score[2]}


def paired_stats(p, selection):
    return {"best": expanded.block_stats(selection, p["calibration_best"], p["truth"], p["block"]),
            "graph": expanded.block_stats(selection, p["graph"], p["truth"], p["block"])}


def freeze():
    old_lock = expanded.verify_lock()
    records, provenance = development()
    registry = read(REGISTRY)
    if (ROOT / "freeze.json").exists():
        raise FileExistsError("Rules are already frozen")
    if not set(records).isdisjoint(registry):
        raise ValueError("An evaluation source entered development")
    shear = [n for n in records if geometry(n) == "rectangular"]
    mhd = [n for n in records if n.startswith(("well_mhd", "local_mhd")) or n == "mhd"]
    others = sorted(set(records) - set(shear) - set(mhd))
    groups = [sorted(shear[j::4] + mhd[j::4] + others[j::4]) for j in range(4)]
    trials = [{} for _ in TRIALS]
    controls = {}
    for j, held in enumerate(groups):
        train = [p for n, p in records.items() if n not in held]
        state = recalibrate.fit(train)
        for name in held:
            packet, raw = records[name]
            selected = recalibrate.predict(state, packet, raw)
            for index, (safe, q) in enumerate(TRIALS):
                values, _ = recalibrate.scores(selected, q, safe=safe)
                predictions, _ = apply(packet, values)
                trials[index][name] = paired_stats(packet, predictions)
            values, _ = original_scores(raw, policy(1.), tail=False)
            controls[name] = paired_stats(packet, apply(packet, values)[0])
        print("Calibration fold", j + 1, held, flush=True)
    summary = [{"index": j, "safe": TRIALS[j][0], "policy": TRIALS[j][1], **objectives(values), "fields": values}
               for j, values in enumerate(trials)]
    choice = {geom: max(summary, key=lambda a: (a[metric], -a["index"])) for geom, metric in
              (("rectangular", "shear_score"), ("cube", "mhd_score"))}
    chosen = {g: {"safe": r["safe"], "policy": r["policy"], "index": r["index"]} for g, r in choice.items()}
    save(ROOT / "calibration.json", {"groups": groups, "choices": chosen, "trials": summary,
                                     "raw_mean": {**objectives(controls), "fields": controls},
                                     "source_prediction_inputs": provenance})
    del provenance
    torch.save({label: recalibrate.fit(list(records.values()), physical=flag)
                for label, flag in (("targeted", True), ("forecast_only", False))}, ROOT / "risk_heads.pt")
    code = {script: digest(script) for script in STUDY_CODE}
    dest = ROOT / "source_at_freeze"
    dest.mkdir(exist_ok=True)
    for script in code:
        (dest / script).write_bytes(Path(script).read_bytes())
    locked = [expanded.ROOT / "freeze.json", ROOT / "calibration.json", ROOT / "risk_heads.pt"]
    save(ROOT / "freeze.json", {"utc": fusion.utc(), "choices": chosen, "registry": registry, "code": code,
        "checked": {str(file): digest(file) for file in locked}, "old_width": old_lock["width"],
        "conditions": COMMON, "draws": 64, "criterion": "Positive total and nonnegative time blocks versus strongest same-input 31; shear additionally zero new versus original graph, reported separately. Compare mean-only at equal edits in each block-gap cell.",
        "coverage": {"fractions": expanded.FRACTIONS,
                     "controls": CONTROLS, "objective": "same-candidate optimal score at exact per-cell identity edits, with control hard vetoes off"}})
    print("Frozen", digest(ROOT / "freeze.json"), chosen, flush=True)


def verify():
    spec = read(ROOT / "freeze.json")
    for name, value in {**spec["checked"], **spec["code"]}.items():
        if digest(name) != value:
            raise ValueError("Frozen dependency changed: " + name)
    return spec, expanded.verify_lock()


def evaluate(name):
    spec, old_lock = verify()
    cfg = spec["registry"][name]
    case, metadata = fusion.prospective_cases(cfg, {**spec, "seed": cfg["seed"]})
    source = read(Path(cfg["file"]).with_suffix(".verify.json"))
    for k, v in cfg["provenance_match"].items():
        if source[k] != v:
            raise ValueError("Holdout member verification failed: " + name)
    assert len(case) == 384
    dest = ROOT / "holdout" / name
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "assignments.npz").exists():
        raise FileExistsError("Source already evaluated: " + name)
    existing = expanded.ROOT / "holdout" / name / "pair_costs.npz"
    if existing.exists():
        kin, stack = fusion.load_pack(existing)
    else:
        raw = classical(case, dest / "classical.npz")
        kin, stack = build_costs(name, case, raw, physics(case, raw, dest / "physics.npz"), dest.parent)
    graph = fusion.prior_permutation(case, kin, stack, fusion.prior_manifest())
    original = early.data_packet(case, kin, stack, graph)
    prior = augment_packet(original, case, kin)
    orig_heads = joint.verify()
    orig_states = torch.load(joint.ROOT / "heads.pt", map_location="cpu", weights_only=False)
    prev, *_ = expanded.decide(prior, prior_ensemble(orig_states, prior),
                               orig_heads["policy_by_geometry"][cfg["geometry"]])
    packet = data_packet(case, kin, stack, graph, width=old_lock["width"], max_extra=old_lock["max_extra"])
    raw_fc = ensemble(stored_ensemble(old_lock), packet)
    heads = torch.load(ROOT / "risk_heads.pt", map_location="cpu", weights_only=False)
    changed, weak = (recalibrate.predict(heads[key], packet, raw_fc) for key in ("targeted", "forecast_only"))
    q = spec["choices"][cfg["geometry"]]
    score, veto = recalibrate.scores(changed, q["policy"], safe=q["safe"])
    matched_controls = {
        "expanded_mean": original_scores(raw_fc, policy(1.), tail=False)[0],
        "raw_same_rule": original_scores(raw_fc, q["policy"], tail=True)[0],
        "forecast_only": recalibrate.scores(weak, q["policy"], safe=q["safe"], veto=False)[0],
    }
    raw_unvetoed = raw_fc.repairs - raw_fc.harm @ (q["policy"]["harm"] * recalibrate.COUNTS +
                                                  q["policy"]["tail"] * np.maximum(recalibrate.COUNTS - 1, 0))
    values = {**matched_controls, "targeted": score,
              "forecast_only": recalibrate.scores(weak, q["policy"], safe=q["safe"])[0],
              "targeted_mean": recalibrate.scores(changed, policy(1.), safe=False)[0],
              "expanded_strict": original_scores(raw_fc, old_lock["policies"][cfg["geometry"]], tail=True)[0]}
    matched_controls["raw_same_rule"] = raw_unvetoed
    predictions, selections = {}, {}
    for key, value in values.items():
        predictions[key], selections[key] = apply(packet, value)
    coverage, budgets = expanded.matched_coverage(packet, selections["targeted"], score, matched_controls)
    assert np.array_equal(coverage["full"][-1], predictions["targeted"])
    predictions.update(graph=graph, previous_joint=prev, earlier_risk=joint.previous_rule(original))
    predictions.update({"kin__" + k: assign(v) for k, v in kin.items()})
    np.savez_compressed(dest / "predictions_before_truth.npz", **predictions)
    np.savez_compressed(dest / "coverage.npz", **coverage)
    geometry_keys = ("window_offset", "edge_offset", "cycle_rows", "cycle_cols", "route_code", "block", "gap",
                     "start", "allowed_edges")
    fusion.write_packet(dest, {**{k: packet[k] for k in geometry_keys},
        **{"pick_" + k: v for k, v in selections.items()}, **{"score_" + k: v for k, v in values.items()},
        **{"coverage_score_" + k: v for k, v in matched_controls.items()},
        "targeted_p_any": 1 - changed.harm[:, 0], "targeted_p_multiple": changed.harm[:, 2:].sum(1),
        "raw_p_any": 1 - raw_fc.harm[:, 0], "raw_p_multiple": raw_fc.harm[:, 2:].sum(1), "veto": veto}, metadata)
    save(dest / "decision_manifest.json", {**metadata, "decided_utc": fusion.utc(), "choice": q, "coverage": budgets,
        "files": {k: digest(dest / k) for k in ("predictions_before_truth.npz", "packet.npz", "coverage.npz")},
        "freeze": digest(ROOT / "freeze.json")})
    truth = case.target
    bound, edge, gain, damage = expanded.truth_bounds(packet, truth)
    np.savez_compressed(dest / "assignments.npz", **predictions, **bound, truth=truth, block=packet["block"],
                       gap=packet["gap"], start=packet["start"], edge_labels=edge, cycle_gain=gain, cycle_damage=damage)
    print("Scored", name, {k: int((v == truth).sum()) for k, v in predictions.items()
                          if not k.startswith("kin__")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "freeze", "evaluate"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_intermixed_args()
    torch.set_num_threads(1)
    if args.stage == "freeze":
        freeze()
    elif args.stage == "prepare":
        prepare(args.workers)
    else:
        for name in args.names:
            evaluate(name)
