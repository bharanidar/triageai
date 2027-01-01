"""Evaluation scorecard: baseline vs TriageAI classifier.

Runs both systems over the 50 held-out test tickets and writes
``eval/scorecard.json`` + ``eval/SCORECARD.md`` with real measured
numbers: category accuracy, urgency accuracy, high-urgency tickets
caught, average response time, and every mistake.

Honesty rule: if no LLM API key is configured, the classifier column
is the rule-based fallback and is labelled as such.  LLM numbers are
only ever reported when a real LLM produced them.

Run:  python -m eval.run_eval
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import llm
from app.classify import classify
from eval.baseline import Baseline, load_csv


def _metrics(rows: list[dict], cat_preds: list[str],
             urg_preds: list[str]) -> dict:
    n = len(rows)
    high_total = sum(1 for r in rows if r["urgency"] == "High")
    high_caught = sum(
        1 for r, p in zip(rows, urg_preds)
        if r["urgency"] == "High" and p == "High"
    )
    return {
        "category_accuracy": round(
            sum(p == r["category"] for p, r in zip(cat_preds, rows)) / n, 4),
        "urgency_accuracy": round(
            sum(p == r["urgency"] for p, r in zip(urg_preds, rows)) / n, 4),
        "high_urgency_total": high_total,
        "high_urgency_caught": high_caught,
        "high_urgency_recall": round(high_caught / high_total, 4)
        if high_total else None,
    }


def run_eval(data_dir: Path, out_dir: Path) -> dict:
    train = load_csv(data_dir / "train.csv")
    test = load_csv(data_dir / "test.csv")

    # --- Baseline ---------------------------------------------------
    baseline = Baseline(train)
    start = time.perf_counter()
    base_cat, base_urg = baseline.predict([r["text"] for r in test])
    base_avg_ms = (time.perf_counter() - start) * 1000 / len(test)

    # --- TriageAI classifier (LLM if a key is set, else fallback) ---
    clf_cat: list[str] = []
    clf_urg: list[str] = []
    modes: set[str] = set()
    human_review_flags = 0
    start = time.perf_counter()
    for row in test:
        result = classify(row["text"])
        clf_cat.append(result.category.value)
        clf_urg.append(result.urgency.value)
        modes.add(result.mode)
        human_review_flags += int(result.human_review)
    clf_avg_ms = (time.perf_counter() - start) * 1000 / len(test)

    if modes == {"llm"}:
        clf_label = f"LLM ({llm.provider()} / {llm.model()})"
        llm_status = "measured with a real LLM API key"
    elif modes == {"fallback"}:
        clf_label = "Rule-based fallback (no LLM key configured)"
        llm_status = "pending - add an LLM API key and re-run this eval"
    else:
        clf_label = "Mixed LLM + fallback (LLM failed on some tickets)"
        llm_status = "partially measured; some tickets fell back"

    mistakes = []
    for row, bc, bu, cc, cu in zip(test, base_cat, base_urg, clf_cat, clf_urg):
        if bc != row["category"] or cc != row["category"] \
                or bu != row["urgency"] or cu != row["urgency"]:
            mistakes.append({
                "id": row["id"],
                "text": row["text"],
                "true_category": row["category"],
                "true_urgency": row["urgency"],
                "baseline_category": bc,
                "baseline_urgency": bu,
                "classifier_category": cc,
                "classifier_urgency": cu,
            })

    scorecard = {
        "test_tickets": len(test),
        "train_tickets": len(train),
        "classifier_label": clf_label,
        "llm_status": llm_status,
        "baseline": {
            **_metrics(test, base_cat, base_urg),
            "avg_response_time_ms": round(base_avg_ms, 2),
        },
        "classifier": {
            **_metrics(test, clf_cat, clf_urg),
            "avg_response_time_ms": round(clf_avg_ms, 2),
            "human_review_flagged": human_review_flags,
        },
        "mistakes": mistakes,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scorecard.json").write_text(
        json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (out_dir / "SCORECARD.md").write_text(
        render_markdown(scorecard), encoding="utf-8")
    return scorecard


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def render_markdown(scorecard: dict) -> str:
    base = scorecard["baseline"]
    clf = scorecard["classifier"]
    lines = [
        "# TriageAI scorecard",
        "",
        f"Held-out test tickets: **{scorecard['test_tickets']}** "
        f"(trained/tuned on {scorecard['train_tickets']} separate tickets).",
        "",
        f"Classifier column: **{scorecard['classifier_label']}**. "
        f"LLM scorecard: {scorecard['llm_status']}.",
        "",
        "| Measure | Baseline (TF-IDF + logistic regression) | "
        f"{scorecard['classifier_label']} |",
        "|---|---|---|",
        f"| Category accuracy | {_pct(base['category_accuracy'])} | "
        f"{_pct(clf['category_accuracy'])} |",
        f"| Urgency accuracy | {_pct(base['urgency_accuracy'])} | "
        f"{_pct(clf['urgency_accuracy'])} |",
        f"| High-urgency tickets caught | "
        f"{base['high_urgency_caught']}/{base['high_urgency_total']} "
        f"({_pct(base['high_urgency_recall'])}) | "
        f"{clf['high_urgency_caught']}/{clf['high_urgency_total']} "
        f"({_pct(clf['high_urgency_recall'])}) |",
        f"| Average response time | {base['avg_response_time_ms']} ms | "
        f"{clf['avg_response_time_ms']} ms |",
        "",
        f"Tickets flagged for human review by the classifier: "
        f"{clf['human_review_flagged']}/{scorecard['test_tickets']}.",
        "",
        "## Mistakes",
        "",
    ]
    if not scorecard["mistakes"]:
        lines.append("No mistakes on the test set.")
    for mistake in scorecard["mistakes"]:
        lines += [
            f"- **#{mistake['id']}** true: {mistake['true_category']} / "
            f"{mistake['true_urgency']} | baseline: "
            f"{mistake['baseline_category']} / {mistake['baseline_urgency']} "
            f"| classifier: {mistake['classifier_category']} / "
            f"{mistake['classifier_urgency']}",
            f"  > {mistake['text']}",
        ]
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=PROJECT_ROOT / "data")
    parser.add_argument("--out-dir", type=Path,
                        default=PROJECT_ROOT / "eval")
    args = parser.parse_args()
    scorecard = run_eval(args.data_dir, args.out_dir)
    print(render_markdown(scorecard))


if __name__ == "__main__":
    main()
