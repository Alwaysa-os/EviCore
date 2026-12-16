"""Verify paper tables from per-run totals, optionally checking private grouped ranks."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scripts.export_diagnostics import POLICIES

HERE = Path(__file__).resolve().parents[1] / "results"


def rank_totals(g):
    # Each positive-bearing score group gives its end rank, width and positive count.
    # Ranks are one-based. Negative-only gaps do not contribute to the AP sum.
    n, pos = g["n"], g["positives"]
    k = (n + 99) // 100
    last = tp = hits = 0
    area = []
    pairs = 0
    for end, width, num in g["groups"]:
        assert last <= end - width and 0 < num <= width and end <= n
        tp += num
        last = end
        area.append(num * tp / end)
        pairs += num * (n - end - (pos - tp) + 0.5 * (width - num))
        if end <= k:
            hits += num
        elif end - width < k:
            # A group straddling k needs the original ID tie-break count, never IDs.
            inside = g["cut_positive"]
            assert max(0, num - (end - k)) <= inside <= min(num, k - (end - width))
            hits += inside
    assert tp == pos and 0 <= hits <= min(pos, k)
    return dict(n=n, positives=pos, precision_sum=math.fsum(area), pair_credit=pairs, hits=hits)


def from_totals(totals):
    """Normalize per-run contributions before averaging across independent seeds."""
    n, pos = totals["n"], totals["positives"]
    k = (n + 99) // 100
    assert 0 < pos < n and 0 <= totals["hits"] <= min(k, pos)
    assert 0 <= totals["precision_sum"] <= pos
    assert 0 <= totals["pair_credit"] <= pos * (n - pos)
    return (
        totals["precision_sum"] / pos,
        totals["pair_credit"] / (pos * (n - pos)),
        totals["hits"] / k,
    )


def metrics(g):
    return from_totals(rank_totals(g))


def rows(filename):
    with (HERE / filename).open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def pair(values, digits=4):
    return [f"{x:.{digits}f}" for x in (mean(values), stdev(values))]


def check_diagnostics():
    # Printed means and sample SDs in Tables 4 and 5, in manuscript order.
    records = rows("diagnostics.csv")
    assert [int(r["seed"]) for r in records] == list(range(42, 47))

    def values(k):
        return [float(r[k]) for r in records]

    reference = [
        "0.7350 0.0040 0.0366 0.0021 0.0739 0.0058 152.4 23.6",
        "0.7321 0.0044 0.0362 0.0020 0.0753 0.0043 158.0 17.3",
        "0.7385 0.0027 0.0375 0.0017 0.0757 0.0035 159.6 14.3",
    ]
    for policy, expected in zip(POLICIES, reference):
        actual = []
        for field in ("roc_auc", "ap", "f1_at_1839", "nc"):
            actual.extend(pair(values(f"{policy}_{field}"), 1 if field == "nc" else 4))
        assert actual == expected.split(), (policy, actual)
    assert all(
        float(r["consensus_action_fixed_ap"])
        > max(float(r["random_ap"]), float(r["risk_greedy_ap"]))
        for r in records
    )
    assert values("same_actions") == values("queries") == values("nonempty") == [10000] * 5
    assert f"{100 * mean(values('queried_positives')) / 2326:.1f}" == "24.8"
    assert sum(values("required")) == 3705
    assert values("mean_full_size") == [2] * 5
    assert pair(values("mean_core_size"), 3) == ["1.191", "0.038"]
    assert pair([100 * v / n for v, n in zip(values("valid"), values("nonempty"))], 2) == [
        "71.36",
        "3.27",
    ]
    assert pair(values("mean_core_removal_delta")) == ["0.3615", "0.0848"]
    assert pair(values("mean_noncore_removal_delta")) == ["0.0609", "0.0122"]
    print(
        "PASS Tables 4-5 | consensus AP wins 5/5 vs each control | 3,705 evidence-required records"
    )


def check_ranking(rank_counts=None):
    reported = {(r["dataset"], r["seed"]): r for r in rows("runs.csv")}
    groups = json.loads((HERE / "metric_totals.json").read_text(encoding="utf-8"))
    if rank_counts is not None:
        with gzip.open(rank_counts, "rt", encoding="utf-8") as fp:
            private = json.load(fp)
        rebuilt = {
            d: {m: {s: rank_totals(g) for s, g in runs.items()} for m, runs in methods.items()}
            for d, methods in private.items()
        }
        assert rebuilt == groups, "Grouped ranks do not match the per-run totals"
        print("PASS private grouped ranks matched all 60 sets of totals")
    ref = json.loads((HERE / "table_reference.json").read_text(encoding="utf-8"))
    assert set(groups) == set(ref) == {"dgraphfin", "elliptic", "tfinance"}
    for d, methods in groups.items():
        assert set(methods) == set(ref[d]) == {"Frozen", "Final", "No-core", "Core-only"}
        per_seed = {}
        for name, runs in methods.items():
            assert list(runs) == list(map(str, range(42, 47)))
            for seed, totals in runs.items():
                row = reported[d, seed]
                assert totals["n"] == int(row["n"]) and totals["positives"] == int(row["positives"])
            ap, auc, precision = zip(*(from_totals(g) for g in runs.values()))
            per_seed[name] = ap
            for seed, value in zip(runs, ap):
                assert abs(value - float(reported[d, seed][name])) < 1e-12
            expected = ref[d][name]
            assert [f"{a:.5f}" for a in ap] == expected["table12"], (d, name, "AP")
            assert f"{mean(ap):.5f}" == expected["table6"]
            assert pair(precision) == expected["table13"]
            if name == "Final":
                assert pair(auc) + pair(ap) == expected["table2"]
            print(
                f"{d:10}  {name:9}  AP {mean(ap):.6f}  AUC {mean(auc):.6f}  P@1% {mean(precision):.6f}"
            )
        gains = [1000 * (a - b) for a, b in zip(per_seed["Final"], per_seed["Frozen"])]
        # Two-sided Student t interval for five paired observations (4 df).
        half = 2.7764451051977987 * stdev(gains) / math.sqrt(5)
        m = mean(gains)
        assert [f"{x:.3f}" for x in (m, m - half, m + half)] == ref[d]["Final"][
            "table6_gain_and_ci"
        ]
    print(
        "PASS Tables 2, 6, 12, 13 | 60 AP values, 12 means, 3 paired intervals, 12 queues, 3 Final summaries"
    )


def check_reports():
    def keyed(name):
        records = rows(name)
        data = {(r["dataset"], r["seed"]): r for r in records}
        assert len(records) == len(data) == 15
        return data

    raw = keyed("runs.csv")
    ctrl = keyed("controller_replay.csv")
    actions = keyed("action_replay.csv")
    assert raw.keys() == ctrl.keys() == actions.keys()
    assert sum(int(r["insufficient"]) for r in raw.values()) == 15354
    assert sum(int(r["active_failed"]) for r in raw.values()) == 15349
    assert sum(int(r["actions"]) for r in actions.values()) == 159991
    assert sum(int(r["queries"]) for r in actions.values()) == 80000
    assert sum(int(r["gt_1e_minus_4"]) for r in actions.values()) == 103
    assert max(float(r["max_abs_logit_error"]) for r in actions.values()) < 0.0007663
    assert sum(int(r["regressors"]) for r in raw.values()) == 90
    for key, r in raw.items():
        a = actions[key]
        assert a["missing"] == "0" and a["actions"] == a["scored"] == r["steps"]
        for col, field in (("bcct", "Final"), ("core_only", "Core-only"), ("no_core", "No-core")):
            assert abs(float(ctrl[key][col + "_replayed_ap"]) - float(r[field])) < 1e-12
            assert float(ctrl[key][col + "_max_error"]) < 0.000004799
    print("PASS local replay summaries | 159,991 logged actions | 45 paired AP checks")
    for d, expected, wins in [
        ("dgraphfin", "0.053582", 4),
        ("elliptic", "0.787329", 5),
        ("tfinance", "0.917484", 5),
    ]:
        keys = [(d, str(s)) for s in range(42, 47)]
        ap = [float(ctrl[k]["bcct_fallback_ap"]) for k in keys]
        count = sum(v > float(raw[k]["Frozen"]) for v, k in zip(ap, keys))
        assert f"{mean(ap):.6f}" == expected and count == wins
        print(
            f"{d:10}  fixed-controller test-only fallback AP {mean(ap):.6f}  {count}/5 above Frozen"
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rank-counts", type=Path, help="Optional private grouped ranks (.json.gz)"
    )
    args = parser.parse_args()
    check_diagnostics()
    check_ranking(args.rank_counts)
    check_reports()
