"""Join completed blind judgments to their separately stored outcome key."""

from collections import Counter, defaultdict
import json
from pathlib import Path

from .data import read_jsonl, write_json


CLASSES = {"explicit": "explicit future purchase", "inferred": "inferred future need",
           "existing": "existing or current purchase only", "insufficient": "insufficient evidence"}


def reveal(folder, judgments):
    folder = Path(folder)
    blind = {row["review_id"]: row for row in read_jsonl(folder / "review-blind.jsonl")}
    key = {row["review_id"]: row for row in read_jsonl(folder / "review-key-reveal-after-judgment.jsonl")}
    rows = read_jsonl(judgments)
    by_arm = defaultdict(Counter)
    linked, ids = [], set()
    for row in rows:
        ident, decision = row["review_id"], row["judgment"]
        if ident not in blind or ident in ids or decision not in CLASSES or not row.get("reviewer_reason"):
            raise ValueError(f"Invalid or repeated review judgment for {ident}.")
        ids.add(ident)
        truth, source = key[ident], blind[ident]
        tally = by_arm[truth["arm"]]
        tally[decision] += 1
        has_outcome = bool((truth.get("outcomes") or {}).get("calls"))
        if decision in {"explicit", "inferred"} and has_outcome:
            linked.append({"review_id": ident, "judgment": decision, "buyer": source["buyer"],
                           "target": source["target"], "source": source["source"],
                           "calls_for_project_verification": truth["outcomes"]["calls"]})
    counts = {}
    for arm, tally in by_arm.items():
        sample = tally.total()
        counts[arm] = {"reviewed": sample, "judgments": dict(tally),
                       "proportion_supporting_advance_evidence": (tally["explicit"]+tally["inferred"])/sample}
    report = {"reviewed": len(rows), "worklist_rows": len(blind), "per_arm": counts,
              "candidates_for_manual_project_verification": linked,
              "confirmed_project_level_matches": None}
    write_json(folder / "evidence-review-summary.json", report)
    return report


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--artifacts", type=Path, required=True)
    cli.add_argument("--judgments", type=Path, required=True)
    args = cli.parse_args()
    result = reveal(args.artifacts, args.judgments)
    print(json.dumps({key: value for key, value in result.items()
                      if key != "candidates_for_manual_project_verification"}, indent=2))
