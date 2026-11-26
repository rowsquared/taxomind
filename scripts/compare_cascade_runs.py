"""
Compare cascade benchmark runs side by side.

Each `kedro run --pipeline=cascade_evaluation --params="cascade_run=<name>,..."`
writes data/08_reporting/cascade_eval/<name>/metrics.json. This script reads all
of them (or the ones named) and prints one row per run.

Usage:
    python scripts/compare_cascade_runs.py
    python scripts/compare_cascade_runs.py laya_all gpt_arbiter --csv out.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path("data/08_reporting/cascade_eval")


def _row(path: Path) -> dict:
    m = json.loads(path.read_text())
    systems = m.get("systems") or {}
    cascade = m.get("cascade") or {}
    backends = m.get("backends") or {}
    row = {"run": m.get("run") or path.parent.name, "n": m.get("n_queries")}
    for step in ("topdown", "bottomup", "arbiter"):
        b = backends.get(step) or {}
        row[f"{step}"] = b.get("model") or b.get("checkpoint") or b.get("backend")
    for system in ("current", "path_a", "path_b", "cascade"):
        row[f"acc_{system}"] = (systems.get(system) or {}).get("accuracy_at_gold_level")
    for key in (
        "agreement_rate",
        "arbiter_accuracy",
        "oracle_accuracy_on_disagreement",
        "path_b_recall_at_k",
        "model_calls_per_query_mean",
        "tokens_per_query_mean",
        "latency_ms_per_query_p50",
        "error_rate",
    ):
        row[key] = cascade.get(key)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", help="run names (default: all)")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--csv", type=Path, help="also write the table to this CSV")
    args = parser.parse_args()

    paths = (
        [args.root / run / "metrics.json" for run in args.runs]
        if args.runs
        else sorted(args.root.glob("*/metrics.json"))
    )
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Missing metrics: {', '.join(missing)}")
    if not paths:
        raise SystemExit(f"No runs found under {args.root}")

    table = pd.DataFrame([_row(p) for p in paths]).set_index("run")
    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.float_format", "{:.3f}".format):
        print(table.T)
    if args.csv:
        table.to_csv(args.csv)


if __name__ == "__main__":
    main()
