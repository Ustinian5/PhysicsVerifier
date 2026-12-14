"""Publish both blinded views after replay. The complete-case subset is sensitivity only."""
import argparse
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import audit_guidance33 as audit, run_guidance33 as run

require = run.require


def paper(detail):
    return dict(hits=sorted(m["root_id"].rsplit("/", 1)[1] for m in detail["matches"]),
                published=detail["published"], locatable=detail["locatable"], failed=bool(detail["failed"]))


def comparison(details, support, panels):
    """Keep a single copy of each arm's scores and one gain/loss list per contrast."""
    require(run.study.comparisons(details, support) == panels, "Panel replay drift")
    keep = [i for i in range(len(support)) if all(not details[k][i]["failed"] for k in run.ARMS)]
    snapshots = {}
    for panel in ("all", "with_direct", "partial_only"):
        scores, deltas = {}, {}
        for contrast, result in panels.items():
            selected = result[panel]
            if selected is None:
                continue
            scores.update(selected["scores"])
            deltas[contrast] = {k: selected[k] for k in ("all_published", "locatable", "gained", "lost")}
        snapshots[panel] = dict(scores=scores, deltas=deltas)
    complete = {k: [v[i] for i in keep] for k, v in details.items()}
    require(keep, "No jointly completed papers")
    snapshots["sensitivity_all_checks_succeeded"] = {
        k: v["all"] for k, v in run.study.comparisons(complete, [support[i] for i in keep]).items()}
    return snapshots


def summarize(out):
    original, publication, release, _ = audit.corpus(out)
    inputs, tasks, freeze = run.verify(out)
    require(read(out/"attempts/1/exit.json")["code"] == 0
            and read(out/"attempts/1/replay.json")["result"] == sha(out/"readout.json")
            and read(out/"codex/attempts/1/exit.json")["code"] == 0
            and read(out/"codex/attempts/1/receipt.json")["result"] == sha(out/"codex/readout.json"),
            "Incomplete scoring or replay")
    primary, verified = audit.collect(out)
    require(primary == read(out/"codex/details.json") and verified == read(out/"codex/readout.json"),
            "Independent scoring not reproducible")
    secondary = read(out/"readout.json")
    machine, counts = run.score(original, publication, release, read(out/"scoring/decisions.json"))
    require(machine == read(out/"scoring/details.json") and secondary["formal_metrics_released"]
            and all(secondary["first_pass"][k]["total"] == v["total"] for k, v in counts.items()),
            "Unreleased or inconsistent machine results")
    data = original["data"]
    records = inputs["roles"]["records"]
    rows = []
    for i, entry in enumerate(freeze["assignments"]):
        key = entry["selected"]
        if key:
            row, items = data["rows"][i], data["deliveries"][i]
            index, = [j for j, item in enumerate(items) if run.study.pair_id(row, item) == key]
            where = run.study._offset(row["prediction"], records[key]["focus"])
            selected = dict(rule_id=items[index]["id"], index=index + 1, start_char=where,
                            pair=key, record_sha256=digest(records[key]))
        else:
            selected = None
        rows.append(dict(i=i+1, id=entry["id"], selected=selected, direct_support=data["direct"][i],
                         roots=primary["P"][i]["gt"], codex={a: paper(primary[a][i]) for a in run.ARMS},
                         machine={a: paper(machine[a][i]) for a in run.ARMS}))
    stages = {r: {field: sum(p[r][field] for p in inputs["roles"]["receipts"])
                  for field in ("total", "accepted")} for r in run.prep.ROLES}
    files = ["inputs.json", "freeze.json", "published_checks.json", "readout.json", "scoring/publication.json",
             "scoring/decisions.json", "scoring/details.json", "codex/readout.json", "codex/details.json",
             "attempts/1/disconnect_acceptance.json", "attempts/1/deployment.json", "attempts/1/replay.json",
             "attempts/1/exit.json", "codex/attempts/1/receipt.json"]
    return dict(experiment=run.prep.NAME, parent=run.direct.NAME, parent_sha256=original["source"],
                date="2026-12-14", developer_panel=True, checker="GPT-OSS-120B medium",
                arms=dict(P="纯首检", R="原规则", L="原规则加位置", G="原规则加位置与核验动作"),
                design="同一 STEP_DIRECT，每组每卷独立首检一次。原规则保持不变，位置按最早合格原句选取。无位置沿用 R。",
                metric="整卷步骤微平均 F1。主报全部发布，首要差 G−P。共同成功卷只作敏感性分析。",
                paired_families=len(rows), roots=sum(r["roots"] for r in rows), role_counts=stages,
                new_checks=len(tasks), reused_checks=len(original["publication"]),
                fallback=[r["i"] for r in rows if not r["selected"]],
                failed=[dict(i=r["i"], arm=a) for r in rows for a in run.ARMS if r["codex"][a]["failed"]],
                new_judgments=verified["new"], reused_judgments=verified["reused"],
                primary_judge="Codex", supplemental_judge="120B", human_gold=False,
                primary=comparison(primary, data["direct"], verified["panels"]),
                supplemental=comparison(machine, data["direct"], secondary["panels"]), rows=rows,
                sha256={f: sha(out/f) for f in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "confirm"])
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    out, _, check = run.host()
    folder = out/"report"
    signature = digest([sha(Path(__file__)), sha(Path(audit.__file__)), audit.FREEZE,
                        sha(out/"readout.json"), sha(out/"codex/readout.json")])

    def publish(attempt):
        run.write(folder/"results.json", summarize(out))
        run.write(attempt/"receipt.json", dict(result=sha(folder/"results.json"), configuration=signature))

    run.runner.detached(folder, args.attempt, signature, publish, args.action == "confirm", check_host=check)


if __name__ == "__main__":
    main()
