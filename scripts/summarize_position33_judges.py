"""Audit saved position-study judgments without generating or modifying a score."""
from collections import Counter
import json
from pathlib import Path

from rule_framework.verified_resume import read, sha
from scripts import audit_auto_position33 as audit


def targets(entry):
    verdict = entry["effective_decision"]
    return set(verdict["root_ids"]) if verdict["disposition"] == "same_root" else set()


def touches(span, roots):
    """Half-open character ranges in the original student text, never locator lines."""
    return any(max(span["start"], root["start_char"]) < min(span["end"], root["end_char"])
               for root in roots)


def diagnosis_comparison():
    out = audit.run.ROOT
    _, rows, _, _, release, codex, _ = audit.packets(out)
    machine = read(out / "scoring/decisions.json")
    paper = {k: b["id"] for b in release["bindings"] for k in b["keys"]}
    audit.require(paper.keys() == machine.keys() == codex.keys(), "Different decision sets")
    index = {r["id"]: r for r in rows}
    counts, disjoint, extra = Counter(), Counter(), Counter()
    for key, sid in paper.items():
        a, b = targets(codex[key]), targets(machine[key])
        if a and a == b:
            counts["exact_positive"] += 1
            roots = [g for g in index[sid]["gt"] if g["error_id"] in {sid + "/" + t for t in a}]
            audit.require(len(roots) == len(a), "Unknown root")
            # A disjoint quote may be an alternative occurrence or a bad citation.
            for judge, entries in (("codex", codex), ("oss120b", machine)):
                if not touches(entries[key]["span"], roots):
                    disjoint[judge] += 1
        elif a and b:
            counts["different_positive_sets"] += 1
        elif b:
            counts["only_oss120b"] += 1
            extra[codex[key]["effective_decision"]["disposition"]] += 1
        elif a:
            counts["only_codex"] += 1
        else:
            counts["neither"] += 1
    return dict(unique=len(paper), before_assignment=counts, codex_on_only_oss120b=extra,
                disjoint_from_all_matched_quotes_among_exact_positive=disjoint,
                machine_status=Counter(v["location_status"] for v in machine.values()))


def position_comparison():
    path = Path("experiments/multi_position33_results.json")
    audit.require(sha(path) == sha(Path("results/multi_position33_20261215/codex/results.json")),
                  "Different publication")
    rows = read(path)["rows"]
    result = {}
    for arm in ("U", "V"):
        a, b = ({(r["id"], k) for r in rows for k in r[j][arm]["hits"]} for j in ("codex", "machine"))
        result[arm] = dict(common=len(a & b), only_codex=len(a - b), only_oss120b=len(b - a))
    return result


if __name__ == "__main__":
    print(json.dumps(dict(multi_after_assignment=position_comparison(),
                          automatic_diagnoses=diagnosis_comparison()), indent=2))
