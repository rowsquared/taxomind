"""
Compare cascade and path-choice benchmark runs side by side.

Each evaluation run writes a metrics.json:
  kedro run --pipeline=cascade_evaluation --params="eval_run=<name>,..."
      -> data/08_reporting/cascade_eval/<name>/metrics.json
  kedro run --pipeline=path_evaluation --params="eval_run=<name>,..."
      -> data/08_reporting/path_eval/<name>/metrics.json

This script reads all of them (or the ones named) and prints one column per run.

Usage:
    python scripts/compare_cascade_runs.py
    python scripts/compare_cascade_runs.py laya_all haiku_paths --csv out.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOTS = (Path("data/08_reporting/cascade_eval"), Path("data/08_reporting/path_eval"))
SYSTEM_KEYS = ("accuracy_at_gold_level", "exact_match_rate", "too_shallow_rate", "too_deep_rate")
RUN_KEYS = (
    "model_calls_per_query_mean",
    "tokens_per_query_mean",
    "latency_ms_per_query_p50",
    "error_rate",
)


def _backend_name(b: dict) -> str:
    return b.get("model") or b.get("checkpoint") or b.get("backend")


def _row(path: Path) -> dict:
    m = json.loads(path.read_text())
    strategy = m.get("strategy") or "cascade"
    systems = m.get("systems") or {}
    backends = m.get("backends") or {}
    row = {
        "run": f"{path.parent.parent.name}/{m.get('run') or path.parent.name}",
        "strategy": strategy,
        "n": m.get("n_queries"),
    }
    if strategy == "path_choice":
        row["backend"] = _backend_name(backends.get("path_choice") or {})
        details = m.get("path_choice") or {}
        main = "path_choice"
        row["recall_at_k"] = details.get("recall_at_k")
    else:
        row["backend"] = " / ".join(
            str(_backend_name(backends.get(s) or {})) for s in ("topdown", "bottomup", "arbiter")
        )
        details = m.get("cascade") or {}
        main = "cascade"
        row["recall_at_k"] = details.get("path_b_recall_at_k")

    row["acc_current"] = (systems.get("current") or {}).get("accuracy_at_gold_level")
    for key in SYSTEM_KEYS:
        row[key] = (systems.get(main) or {}).get(key)
    if strategy == "cascade":
        for system in ("path_a", "path_b"):
            row[f"acc_{system}"] = (systems.get(system) or {}).get("accuracy_at_gold_level")
        row["agreement_rate"] = details.get("agreement_rate")
    for key in RUN_KEYS:
        row[key] = details.get(key)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", help="run names (default: all)")
    parser.add_argument("--csv", type=Path, help="also write the table to this CSV")
    args = parser.parse_args()

    found = [p for root in ROOTS for p in sorted(root.glob("*/metrics.json"))]
    if args.runs:
        paths = [p for p in found if p.parent.name in args.runs]
        missing = set(args.runs) - {p.parent.name for p in paths}
        if missing:
            raise SystemExit(f"No metrics for: {', '.join(sorted(missing))}")
    else:
        paths = found
    if not paths:
        raise SystemExit(f"No runs found under {', '.join(map(str, ROOTS))}")

    table = pd.DataFrame([_row(p) for p in paths]).set_index("run")
    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.float_format", "{:.3f}".format):
        print(table.T)
    if args.csv:
        table.to_csv(args.csv)


if __name__ == "__main__":
    main()
