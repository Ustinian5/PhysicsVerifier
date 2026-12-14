"""Replay a blinded semantic audit of the frozen 33-paper publications, CPU only."""
import argparse
from pathlib import Path

from rule_framework import step_match_lines as lines
from scripts import expert_direct33 as run

read, sha, digest, require = run.read, run.sha, run.digest, run.require
PUBLISHED = "23b5c7a4afee4ae0709db25a2bd48f52f9260f1012784d680009d4e816bf45d7"
PRIMARY = "752f2a85e50a8726432aa9c5080343a0453140bff68d877ecdf2be937353a39b"
FOLDER = "offline_verification"


def combine(parts, keys):
    """Reviewers saw only short hashes. Reject duplicate, ambiguous or missing IDs."""
    full = {k[:10]: k for k in keys}
    require(len(full) == len(keys), "Ambiguous review ID")
    values = {}
    for part in parts:
        for short, value in part.items():
            require(short in full and full[short] not in values, "Duplicate or unbound review")
            values[full[short]] = value
    require(set(values) == set(keys), "Missing reviews")
    return values


def evaluate(out, parts):
    require(sha(out / "published_checks.json") == PUBLISHED and sha(out / "readout.json") == PRIMARY,
            "Expected the frozen primary run")
    data, _ = run.verify(out)
    primary = read(out / "readout.json")
    require(primary["freeze"] == sha(out / "freeze.json") and primary["formal_metrics_released"],
            "Primary readout is not bound to these inputs")
    bindings = read(out / "scoring/publication.json")["bindings"]
    records = {(v["id"], v["arm"]): v for v in read(out / "published_checks.json")}
    keys = {k for b in bindings for k in b["keys"]}
    require(len(keys) == primary["unique_judgments"] and len(records) == len(bindings) == 66,
            "Wrong publication coverage")
    decisions = combine(parts, keys)
    rows = {r["id"]: r for r in data["rows"]}
    details = {a: [] for a in run.ARMS}
    for binding in bindings:
        sid, arm = binding["id"], binding["arm"]
        row, record = rows[sid], records.pop((sid, arm))
        require(binding["result_sha256"] == record["sha256"], "Changed diagnosis source")
        items = []
        for k, diagnosis in zip(binding["keys"], record["diagnostics"], strict=True):
            require(digest([sid, lines.messages(row, diagnosis)]) == k, "Wrong diagnosis binding")
            item = lines.validate(row, decisions[k])
            require(item["location_status"] in ("located", "no_passage"), "Invalid evidence " + k[:10])
            items.append(item)
        details[arm].append(lines.original.score_row(
            row, record, [v["effective_decision"] for v in items], [v["span"] for v in items]))
    require(all([r["id"] for r in group] == list(rows) for group in details.values()), "Unpaired results")
    panels = run.summary(details, data["direct"])
    for arm, score in panels["all"]["scores"].items():
        require(all(score[k] == primary["scores"][arm][k] for k in ("published", "questions", "gt", "failed")),
                "Changed denominators")
    return details, dict(primary_sha256=PRIMARY, checks_sha256=PUBLISHED, decisions_sha256=digest(decisions),
                         reviewed=len(keys), human_gold=False, panels=panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "confirm"])
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    node = run.runner.node
    node.check_host()
    out = node.RUNS / run.NAME
    audit = out / FOLDER
    parts = [read(audit / str(i) / "decisions.json") for i in range(1, 4)]
    signature = digest([sha(Path(__file__)), PRIMARY, PUBLISHED, parts])

    def score(folder):
        details, report = evaluate(out, parts)
        run.write(audit / "details.json", details)
        run.write(audit / "readout.json", report)
        run.write(folder / "receipt.json", dict(configuration=signature, result=sha(audit / "readout.json"),
                                               details=sha(audit / "details.json")))

    run.runner.detached(audit, args.attempt, signature, score, args.action == "confirm", check_host=node.check_host)


if __name__ == "__main__":
    main()
