"""Aggregate DGraphFin Tables 4 and 5 from upstream exports without exporting IDs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

POLICIES = ("random", "risk_greedy", "consensus_action_fixed")


def actions(path):
    records = {}
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            t = json.loads(line)
            assert t["query"] not in records
            records[t["query"]] = tuple(s["action_id"] for s in t["ledger"])
    return records


def collect(up, seed):
    data = json.loads((up / "experiment_results.json").read_text(encoding="utf-8"))
    cfg = data["config"]
    assert cfg["evaluation"]["seed"] == seed
    assert (cfg["navigator"]["max_steps"], cfg["navigator"]["max_candidates"]) == (2, 48)
    policy = data["navigation_policies"]
    row = {"seed": seed}
    for key in POLICIES:
        pred = policy[key]["prediction"]
        assert pred["n"] == 183840 and pred["k"] == 1839
        for field in ("ap", "roc_auc", "f1_at_1839"):
            row[f"{key}_{field}"] = pred[field]
        row[f"{key}_nc"] = policy[key]["boundary_movement"]["net_correct_boundary_moves"]

    raw = actions(up / "trajectories_consensus_action_fixed.jsonl")
    gated = actions(up / "trajectories_consensus_transport_fixed.jsonl")
    assert raw.keys() == gated.keys()
    row["queries"] = len(raw)
    row["same_actions"] = sum(raw[q] == gated[q] for q in raw)
    row["queried_positives"] = policy[POLICIES[-1]]["scheduled_test_positives"]
    with (up / "minimal_cores.jsonl").open(encoding="utf-8") as fp:
        records = [json.loads(line) for line in fp]
    assert len(records) == len(gated) and {c["query"] for c in records} == gated.keys()
    for c in records:
        assert len(gated[c["query"]]) == c["full_size"]
        assert c["core_size"] == len(c["core_indices"])
    ledgers = [c for c in records if c["full_size"]]
    valid = [c for c in ledgers if c["sufficient"]]
    needed = [c for c in valid if c["evidence_required"] and c["core_size"]]
    row.update(
        nonempty=len(ledgers),
        valid=len(valid),
        required=len(needed),
        mean_full_size=mean(c["full_size"] for c in ledgers),
        mean_core_size=mean(c["core_size"] for c in needed),
        mean_core_removal_delta=mean(
            abs(c["full_logit"] - c["without_core_logit"]) for c in needed
        ),
        mean_noncore_removal_delta=mean(abs(c["full_logit"] - c["core_logit"]) for c in needed),
    )
    for k in (
        "mean_full_size",
        "mean_core_size",
        "mean_core_removal_delta",
        "mean_noncore_removal_delta",
    ):
        assert abs(row[k] - data["dynamic_core"][k]) < 1e-10
    return row


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Contains seed42/upstream through seed46/upstream")
    parser.add_argument("output", type=Path, help="New CSV path")
    args = parser.parse_args()
    rows = [collect(args.root / f"seed{s}" / "upstream", s) for s in range(42, 47)]
    with args.output.open("x", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Matched raw and gated actions:",
        sum(r["same_actions"] for r in rows),
        "of",
        sum(r["queries"] for r in rows),
    )
