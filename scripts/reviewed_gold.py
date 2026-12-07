"""
Build a reviewed gold set from gold_audit runs (+ hand review) and re-score benchmark runs.

1. Drift: agreement between two or more Sonnet audit runs of the same queries
   (verdicts, chosen code, record quality; Cohen's kappa on the gold verdict).
2. Reviewed gold, per query, in this order of precedence:
   - ``human``: the hand-review code (review_results.csv), when given;
   - ``audit_agree``: every audit run names the same valid code;
   - ``adjudicated``: the runs disagree (or one failed) and the adjudicator
     (``--adjudicator``, e.g. opus) decided; it sees both reviews and may pick any code.
     Decisions are cached in ``<taxonomy>_adjudication.csv`` and reused;
   - without an adjudicator: ``audit_common_ancestor`` (same branch -> deepest
     shared code) or ``unresolved`` (excluded from reviewed scores).
3. Re-scores every cascade_eval / path_eval comparison.csv whose queries match the
   gold set (same query_id -> same original target), against the original and the
   reviewed gold, with the benchmark's rule (right at the gold code's level).

Usage:
    python scripts/reviewed_gold.py --taxonomy ISCO \
        --audits audit_haiku_paths audit_haiku_paths_run2 \
        --review data/08_reporting/gold_audit/audit_haiku_paths/review_results.csv \
        --adjudicator opus
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, "src")
from taxomind.pipelines.cascade_evaluation.nodes import _ancestors, _correct_at  # noqa: E402

AUDIT_ROOT = Path("data/08_reporting/gold_audit")
RUN_ROOTS = [Path("data/08_reporting/path_eval"), Path("data/08_reporting/cascade_eval")]
SYSTEM_COLUMNS = ["current_code", "path_choice_code", "path_a_code", "path_b_code", "cascade_code"]


def kappa(a: pd.Series, b: pd.Series) -> float:
    cats = sorted(set(a) | set(b))
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def relation(x, y, anc):
    if not isinstance(x, str) or not isinstance(y, str) or x not in anc or y not in anc:
        return "n/a"
    if x == y:
        return "same"
    if anc[x].get(max(anc[y])) == y or anc[y].get(max(anc[x])) == x:
        return "same_branch"
    return "different"


def common_ancestor(codes, anc):
    chains = [anc[c] for c in codes]
    best = None
    for level in sorted(chains[0]):
        vals = {ch.get(level) for ch in chains}
        if len(vals) == 1 and None not in vals:
            best = vals.pop()
        else:
            break
    return best


def drift(audits, anc):
    base = audits[0][1]
    out = {}
    for name, other in audits[1:]:
        m = base.merge(other, on="query_id", suffixes=("_1", "_2"))
        m = m[m["error_1"].isna() & m["error_2"].isna()]
        rel = [relation(x, y, anc) for x, y in zip(m["best_code_1"], m["best_code_2"])]
        out[f"{audits[0][0]} vs {name}"] = {
            "n": len(m),
            "gold_verdict_agreement": float((m["gold_verdict_1"] == m["gold_verdict_2"]).mean()),
            "gold_verdict_kappa": kappa(m["gold_verdict_1"], m["gold_verdict_2"]),
            "gold_ok_agreement": float((m["gold_verdict_1"].eq("correct") == m["gold_verdict_2"].eq("correct")).mean()),
            "prediction_verdict_agreement": float((m["prediction_verdict_1"] == m["prediction_verdict_2"]).mean()),
            "best_code_same": rel.count("same") / len(m),
            "best_code_same_branch": rel.count("same_branch") / len(m),
            "best_code_different_branch": rel.count("different") / len(m),
            "record_quality_agreement": float((m["record_quality_1"] == m["record_quality_2"]).mean()),
            "gold_verdict_crosstab": pd.crosstab(m["gold_verdict_1"], m["gold_verdict_2"]).to_dict(),
        }
    return out


def load_params():
    params = {}
    for f in sorted(Path("conf/base").glob("parameters*.yml")):
        params.update(yaml.safe_load(f.read_text()) or {})
    return params


def run_adjudication(taxonomy, audits, todo, anc, tax, adjudicator, cache_path):
    """Adjudicate query_ids in ``todo``; reuse error-free cached decisions."""
    from taxomind.pipelines.gold_audit.adjudicate import adjudicate
    from taxomind.pipelines.path_inference.nodes import load_reference_text
    from taxomind.utils.choosers import load_backend
    from taxomind.utils.prompting import resolve_profile

    cached = pd.DataFrame()
    if cache_path.exists():
        cached = pd.read_csv(cache_path, dtype={"adjudicated_code": str})
        cached = cached[cached["adjudication_error"].isna() & cached["query_id"].isin(todo)]
    need = [q for q in todo if q not in set(cached.get("query_id", []))]
    print(f"adjudication: {len(todo)} disagreements, {len(cached)} cached, {len(need)} to send to {adjudicator}")
    if need:
        params = load_params()
        profiles = params.get("taxonomy_profiles") or {}
        profile = resolve_profile(taxonomy, profiles)
        reference = load_reference_text("data/03_primary/taxonomies/contrastive", taxonomy)
        labels = {c: " ".join(str(l).split()) for c, l in zip(tax["code"], tax["label"])}
        definitions = {c: " ".join(str(d).split()) for c, d in zip(tax["code"], tax["definition"].fillna(""))}
        first = audits[0][1].set_index("query_id")
        items = []
        for q in need:
            reviews = []
            for _, a in audits:
                r = a.set_index("query_id").loc[q]
                reviews.append({"code": r["best_code"] if isinstance(r["best_code"], str) else None,
                                "reason": r.get("reason"), "record_quality": r.get("record_quality")})
            f = first.loc[q]
            items.append({"query_id": q, "record": f["record"], "original_code": f["gold_code"],
                          "predictions": {"path choice": f.get("prediction_code"), "current engine": f.get("current_code")},
                          "reviews": reviews})
        chooser = load_backend(adjudicator, params["choice_backends"])
        fresh = adjudicate(items, labels, anc, reference, definitions, profile, chooser)
        print(f"adjudicator tokens: input {chooser.prompt_tokens}, output {chooser.completion_tokens}; "
              f"errors {int(fresh['adjudication_error'].notna().sum())}")
        old = pd.read_csv(cache_path, dtype={"adjudicated_code": str}) if cache_path.exists() else pd.DataFrame()
        keep = old[~old["query_id"].isin(fresh["query_id"])] if len(old) else old
        pd.concat([keep, fresh]).to_csv(cache_path, index=False)
        cached = pd.concat([cached, fresh])
    return cached.set_index("query_id")


def build_reviewed(audits, review, anc, adjudicated=None):
    gold = audits[0][1][["query_id", "gold_code", "record"]].rename(columns={"gold_code": "original_code"})
    codes = {}
    for name, a in audits:
        ok = a[a["error"].isna()].set_index("query_id")["best_code"]
        codes[name] = ok
    human = review.set_index("query_id")["human_code"] if review is not None else pd.Series(dtype=str)
    rows = []
    for _, g in gold.iterrows():
        q = g["query_id"]
        h = human.get(q)
        if isinstance(h, str) and h in anc:
            rows.append({"reviewed_code": h, "source": "human"})
            continue
        found = [codes[n].get(q) for n in codes]
        found = [c for c in found if isinstance(c, str) and c in anc]
        if not (len(found) == len(codes) and len(set(found)) == 1) and adjudicated is not None:
            a = adjudicated.loc[q] if q in adjudicated.index else None
            if a is not None and isinstance(a["adjudicated_code"], str) and a["adjudicated_code"] in anc:
                rows.append({"reviewed_code": a["adjudicated_code"], "source": "adjudicated"})
                continue
        if len(found) < len(codes):
            rows.append({"reviewed_code": None, "source": "unresolved"})
        elif len(set(found)) == 1:
            rows.append({"reviewed_code": found[0], "source": "audit_agree"})
        elif all(relation(found[0], c, anc) in ("same", "same_branch") for c in found):
            rows.append({"reviewed_code": common_ancestor(found, anc), "source": "audit_common_ancestor"})
        else:
            rows.append({"reviewed_code": None, "source": "unresolved"})
    out = pd.concat([gold.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    for n in codes:
        out[f"audit_{n}"] = out["query_id"].map(codes[n])
    if adjudicated is not None:
        out = out.merge(adjudicated.reset_index()[["query_id", "adjudicated_code", "adjudication_confidence",
                                                    "adjudication_reason"]], on="query_id", how="left")
    out["reviewed_level"] = out["reviewed_code"].map(lambda c: max(anc[c]) if c in anc else None)
    out["changed"] = out["reviewed_code"].notna() & (out["reviewed_code"] != out["original_code"])
    return out


def score(df, col, target_col, anc):
    rows = df[df[target_col].isin(anc.keys())]
    n = len(rows)
    if not n:
        return None
    correct = sum(_correct_at(p, t, max(anc[t]), anc) for p, t in zip(rows[col], rows[target_col]))
    pred_lvl = [max(anc[p]) if p in anc else None for p in rows[col]]
    gold_lvl = [max(anc[t]) for t in rows[target_col]]
    pairs = [(p, g) for p, g in zip(pred_lvl, gold_lvl) if p is not None]
    return {
        "n": n,
        "accuracy": correct / n,
        "exact": float((rows[col] == rows[target_col]).mean()),
        "too_shallow": sum(p < g for p, g in pairs) / n,
        "too_deep": sum(p > g for p, g in pairs) / n,
    }


def rescore(reviewed, anc):
    results = []
    for root in RUN_ROOTS:
        for comp in sorted(root.glob("*/comparison.csv")):
            df = pd.read_csv(comp, dtype=str)
            df["query_id"] = df["query_id"].astype(int)
            m = df.merge(reviewed[["query_id", "original_code", "reviewed_code"]], on="query_id")
            if len(m) < len(reviewed) or not (m["target_code"] == m["original_code"]).all():
                print(f"skip {comp}: different queries", file=sys.stderr)
                continue
            for col in SYSTEM_COLUMNS:
                if col not in m.columns:
                    continue
                o, r = score(m, col, "original_code", anc), score(m, col, "reviewed_code", anc)
                results.append({
                    "run": f"{root.name}/{comp.parent.name}", "system": col.replace("_code", ""),
                    "acc_original_gold": o["accuracy"], "acc_reviewed_gold": r["accuracy"],
                    "exact_reviewed": r["exact"], "too_shallow_reviewed": r["too_shallow"],
                    "too_deep_reviewed": r["too_deep"], "n_reviewed": r["n"],
                })
    res = pd.DataFrame(results)
    # the current engine appears in every run: keep it once
    cur = res[res["system"] == "current"].head(1).assign(run="(any)")
    return pd.concat([cur, res[res["system"] != "current"]]).sort_values("acc_reviewed_gold", ascending=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--taxonomy", default="ISCO")
    ap.add_argument("--audits", nargs="+", required=True)
    ap.add_argument("--review", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/08_reporting/gold_audit/reviewed"))
    ap.add_argument("--adjudicator", help="choice_backends name (e.g. opus) to decide disagreements")
    args = ap.parse_args()

    tax = pd.read_parquet(f"data/03_primary/taxonomies/index/{args.taxonomy}.parquet")
    tax["code"] = tax["code"].astype(str)
    anc = _ancestors(tax)
    audits = []
    for name in args.audits:
        a = pd.read_csv(AUDIT_ROOT / name / "audit.csv", dtype=str)
        a["query_id"] = a["query_id"].astype(int)
        audits.append((name, a))
    review = None
    if args.review:
        review = pd.read_csv(args.review, dtype=str)
        review["query_id"] = review["query_id"].astype(int)

    args.out.mkdir(parents=True, exist_ok=True)
    d = drift(audits, anc) if len(audits) > 1 else {}
    adjudicated = None
    if args.adjudicator:
        human_ids = set(review["query_id"][review["human_code"].isin(anc.keys())]) if review is not None else set()
        by_run = [a[a["error"].isna()].set_index("query_id")["best_code"] for _, a in audits]
        todo = []
        for q in audits[0][1]["query_id"]:
            if q in human_ids:
                continue
            found = [r.get(q) for r in by_run]
            if not (all(isinstance(c, str) and c in anc for c in found) and len(set(found)) == 1):
                todo.append(int(q))
        adjudicated = run_adjudication(args.taxonomy, audits, todo, anc, tax, args.adjudicator,
                                       args.out / f"{args.taxonomy}_adjudication.csv")
    reviewed = build_reviewed(audits, review, anc, adjudicated)
    scores = rescore(reviewed, anc)
    reviewed.to_csv(args.out / f"{args.taxonomy}_gold_reviewed.csv", index=False)
    scores.to_csv(args.out / f"{args.taxonomy}_rescored_runs.csv", index=False)
    summary = {
        "audits": args.audits,
        "drift": d,
        "sources": reviewed["source"].value_counts().to_dict(),
        "changed_vs_original": int(reviewed["changed"].sum()),
        "reviewed_level_share": reviewed["reviewed_level"].value_counts(normalize=True).sort_index().to_dict(),
        "original_level_share": reviewed["original_code"].map(lambda c: max(anc[c]) if c in anc else None)
        .value_counts(normalize=True).sort_index().to_dict(),
    }
    (args.out / f"{args.taxonomy}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "drift"}, indent=1, default=str))
    for k, v in d.items():
        print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if x != "gold_verdict_crosstab"})
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
