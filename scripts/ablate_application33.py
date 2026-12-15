"""Single blind ablation of expert references from the 15 December L requests."""
import argparse
import json
from pathlib import Path

from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import audit_application33 as parent, run_application33 as experiment

direct, base, runner = experiment.direct, experiment.base, experiment.runner
require, write = direct.require, direct.write
NAME = "location_no_rules33_20261215"
ROOT = Path("results") / NAME
SOURCE = "656bc17941f70ea1282f9523cdadde32900c0a55c8a95aa67edbee308c441a18"
ARMS = ("N", "L")  # no material first, so differences measure the contribution of L


def remove_rules(messages):
    """Delete the reference array and its sole pointer, preserving the actual L wire format."""
    prompt = experiment.app.PROMPT
    obj = json.loads(messages[1]["content"], object_pairs_hook=experiment.prep.unique)
    require(messages == experiment.prior.study._messages(prompt, obj)
            and list(obj) == ["question", "prediction", "context", direct.FIELD, "Designated step"],
            "Not a frozen location request")
    refs = obj.pop(direct.FIELD)
    step = obj["Designated step"]
    require(set(step) == {"quote", "occurrence", "rule"} and 3 <= len(refs) <= 6,
            "Unexpected guidance or missing location")
    rule = step.pop("rule")
    require(sum(r["id"] == rule for r in refs) == 1, "Inconsistent material link")
    experiment.prior.study._offset(obj["prediction"], step)
    clean = experiment.prior.study._messages(prompt, obj)
    base.checker.assert_no_control_tokens(clean)
    return clean


def prepare(out):
    old = out.parent/experiment.app.NAME
    require(sha(old/"codex/results.json") == SOURCE, "Unregistered comparison")
    sig, inputs, records, release, codex, _ = parent.packets(old)
    previous = read(old/"codex/results.json")
    require(previous["codex"] == sig and previous["supplemental"] and
            all(sha(old/f) == h for f, h in previous["sha256"].items()), "Source judgments changed")
    machine = read(old/"scoring/decisions.json")
    keys = {k for b in release["bindings"] if b["arm"] == "L" for k in b["keys"]}
    rows = inputs["original"]["data"]["rows"]
    controls = [records[r["id"], "L"] for r in rows]
    requests = [read(old/"checks/L"/r["id"]/"request.json")["request"] for r in rows]
    frozen = dict(rows=rows, controls=controls, parent_requests=requests, targets=[g["root"] for g in inputs["guides"]],
                  codex={k: codex[k] for k in keys}, machine={k: machine[k] for k in keys},
                  previous=[{kind: p[kind]["L"] for kind in ("codex", "machine")} for p in previous["rows"]])
    for kind in ("codex", "machine"):
        require(grade(frozen, controls, frozen[kind], kind)[0] == read(old/("codex" if kind=="codex" else "scoring")/"details.json")["L"],
                "Original scores do not replay")
    write(out/"inputs.json", frozen)
    write(out/"freeze.json", panel(frozen)[1])


def panel(inputs):
    rows = inputs["rows"]
    require(len({r["id"] for r in rows}) == len(rows) == 33 and sum(len(r["gt"]) for r in rows) == 109
            and digest(base.judge.contract()) == direct.JUDGE, "Cohort or scorer changed")
    tasks, assignments = [], []
    for row, old, req, target in zip(rows, inputs["controls"], inputs["parent_requests"], inputs["targets"], strict=True):
        sid = row["id"]
        msg = remove_rules(req["messages"])
        obj = json.loads(msg[1]["content"])
        require(all(obj[k] == row[k] for k in ("question", "prediction", "context"))
                and old["id"] == sid and old["arm"] == "L" and target in {e["root_id"] for e in row["roots"]}
                and dict(req, messages=msg) == experiment.prep.body(msg, base.judge.contract()["model"]),
                "Unexpected comparison")
        tasks.append((sid, msg))
        assignments.append(dict(id=sid, L=digest(req["messages"]), N=digest(msg),
                                location=digest(obj["Designated step"]), control=old["sha256"]))
    code = {p.name: sha(p) for p in map(Path, [__file__, experiment.__file__, parent.__file__,
                                            experiment.app.__file__, direct.__file__, runner.__file__])}
    return tasks, dict(experiment=NAME, parent=experiment.app.NAME, source=SOURCE,
                       source_freeze=parent.FREEZE, inputs=digest(inputs), code=code,
                       assignments=assignments, score=direct.JUDGE, metric="all_published",
                       arms=list(ARMS), contrast="L-N", primary="Codex", supplemental="120B",
                       intervention="remove Reference material and Designated step.rule only",
                       new_first_checks=len(tasks), repeated_checks=0)


def verify(out):
    inputs = read(out/"inputs.json")
    tasks, signature = panel(inputs)
    require(signature == read(out/"freeze.json"), "Unregistered input or code")
    return inputs, tasks


def grade(inputs, outputs, judgments, kind):
    details, values = [], []
    for row, result, expected in zip(inputs["rows"], outputs, inputs["previous"], strict=True):
        require(result["id"] == row["id"], "Changed order")
        keys = [digest([row["id"], lines.messages(row, d)]) for d in result["diagnostics"]]
        group = [judgments[k] for k in keys]
        detail = lines.original.score_row(row, result, [v["effective_decision"] for v in group],
                                          [v["span"] for v in group])
        if result["arm"] == "L":
            require(parent.summary.paper(detail) == expected[kind], "Baseline regrade mismatch")
        details.append(detail)
        values.extend(group)
    return details, base.judge.counts(values)


def paired(inputs, new, judgments, kind):
    contents = [new, inputs["controls"]]
    results = [grade(inputs, outputs, judgments, kind) for outputs in contents]
    details = {a: v[0] for a, v in zip(ARMS, results, strict=True)}
    stats = base.assess(dict(protocol=lines.VERSION, first_pass={a: v[1] for a, v in zip(ARMS, results, strict=True)},
                             recorded_tasks={a: len(v) for a, v in details.items()},
                             coverage=dict(evaluated_questions=33, evaluated_active_roots=109),
                             provisional_scores={a: direct.step_match.summarize(v) for a, v in details.items()}))
    if stats["formal_metrics_released"]:
        panel = direct.score_panel(dict(zip(direct.ARMS, details.values(), strict=True)), range(33))
        require(list(panel.pop("scores").values()) == list(stats["scores"].values()), "Denominator mismatch")
        stats.update(panel)
        guides = [dict(id=r["id"], root=t) for r, t in zip(inputs["rows"], inputs["targets"], strict=True)]
        stats["target_hits"] = parent.target_hits(details, guides)
    return details, stats


def measure(out, endpoint, tokenizer=None, client=None):
    inputs, tasks = verify(out)
    cfg = base.judge.contract()
    require(endpoint in experiment.URLS, "Invalid service")
    config = dict(model=cfg["model"], fixed_harmony_date=cfg["fixed_harmony_date"], limits=cfg["limits"],
                  api_base=endpoint, online_reference_visible=False, freeze=sha(out/"freeze.json"))
    plan = dict(configuration=config, configuration_sha256=digest(config))
    new = []
    for n, (sid, msg) in enumerate(tasks, 1):
        folder = out/"checks/N"/sid
        require(not (out/"STOP").exists() and (client or (folder/"result.json").exists()), "Stopped or missing")
        write(folder/"endpoint.json", endpoint)
        saved = base.transport.request_once(out, folder, msg, 16384, direct.validate, plan, tokenizer, client,
                                            available=cfg["limits"]["request_timeout_seconds"])
        require(read(folder/"request.json")["request"] == dict(inputs["parent_requests"][n-1], messages=msg)
                and not saved["resampled"] and saved["status"] in ("complete", "content_failure"),
                "Checker contract mismatch")
        new.append(dict(id=sid, arm="N", status=saved["status"], failed=saved["status"]=="content_failure",
                        diagnostics=saved["value"] or [], sha256=sha(folder/"result.json")))
        if client is not None:
            atomic(out/"progress.json", dict(completed=n, total=len(tasks)))
    write(out/"published_checks.json", new)
    checks = {(r["id"], r["arm"]): r for r in new+inputs["controls"]}
    source = dict(arms=list(ARMS), freeze=sha(out/"freeze.json"), published=sha(out/"published_checks.json"),
                  parent=SOURCE)
    coverage = dict(evaluated_questions=len(tasks), evaluated_active_roots=109)
    cfg, release, jobs = base.judge.bind(out/"scoring", (inputs["rows"], checks, coverage, source), out/"blind_judge")
    decisions = dict(inputs["machine"])
    todo = [k for k in jobs if k not in decisions]
    for n, k in enumerate(todo, 1):
        require(not (out/"STOP").exists(), "Stopped before judgment")
        row, messages = jobs[k]
        route = out/"blind_judge/judgments"/k/"transport.json"
        require(not route.exists() or read(route)["api_base"] == endpoint, "Unexpected judge endpoint")
        saved = base.judge.request(out/"blind_judge", k, row, messages, cfg, endpoint, client, tokenizer)
        require(saved and saved["status"] in ("complete", "content_failure"), "Missing judgment")
        decisions[k] = saved["value"] if saved["status"] == "complete" else dict(
            location_status="content_failure", reason=saved["reason"], span=None,
            effective_decision=dict(disposition="unclear", root_ids=[], source_quote="",
                                    rationale="No usable first-round judgment."))
        if client is not None:
            atomic(out/"scoring/progress.json", dict(completed=n, total=len(todo)))
    require(decisions.keys() == jobs.keys(), "Incomplete scoring")
    details, report = paired(inputs, new, decisions, "machine")
    write(out/"scoring/decisions.json", decisions)
    write(out/"scoring/details.json", details)
    report.update(new=len(todo), reused=len(inputs["machine"]), publication=digest(release),
                  decisions=digest(decisions), details=digest(details))
    write(out/"readout.json", report)
    return report


def host():
    parent_out, on13, check = experiment.host()
    return parent_out.parent/NAME, on13, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify", "run", "confirm", "replay"])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        out = ROOT
        prepare(out)
    else:
        out, on13, check = host()
    _, tasks = verify(out)
    if args.action in ("prepare", "verify"):
        print(len(tasks), sha(out/"freeze.json"))
        return
    runner.serve_batch(args, out, lambda *a: measure(out, *a), on13, check)


if __name__ == "__main__":
    main()
