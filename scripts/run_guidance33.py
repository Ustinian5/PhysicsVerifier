"""Run one L and G first check per bound paper. Reuse P/R and identical judgments."""
import argparse
import socket
from pathlib import Path

from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import expert_direct33 as direct, expert_guidance33 as study, prepare_guidance33 as prep


base, runner, require, write = direct.base, direct.runner, direct.require, direct.write
ARMS = ("P", "R", "L", "G")
PREVIOUS = "bee0cfd848584fc428bb8c3d50e56b5f99ac45797712de2c8055faaa230cedb0"
CODE = ("expert_direct33", "audit_expert_direct33", "expert_guidance33", "prepare_guidance33",
        "run_guidance33", "score_step_exam_reference", "step_judge_release", "replicate_expert_skill")


def panel(inputs):
    original, roles = inputs["original"], inputs["roles"]
    require(digest(original) == PREVIOUS and roles["source"] == prep.OLD_FREEZE
            and digest(base.judge.contract()) == direct.JUDGE, "Incorrect parent or scorer")
    data = original["data"]
    scheduled, assignments, seen = [], [], set()
    for i, (row, items) in enumerate(zip(data["rows"], data["deliveries"], strict=True), 1):
        sid = row["id"]
        keys = [study.pair_id(row, item) for item in items]
        records = {k: roles["records"][k] for k in keys}
        seen.update(keys)
        arms = study.messages(row, items, records)
        choice = study._select(row, items, records)
        key = keys[choice[0]] if choice else None
        assignments.append(dict(id=sid, selected=key, inputs={k: digest(v) for k, v in arms.items()}))
        if choice:
            require(len({digest(v) for v in arms.values()}) == 4, "Missing intervention")
            for arm in (("L", "G") if i % 2 else ("G", "L")):
                scheduled.append((sid, arm, arms[arm]))
        else:
            require(arms["G"] == arms["L"] == arms["R"], "Unexpected fallback")
    require(len(seen) == len(roles["records"]) == 122, "Incomplete role record")
    signature = dict(source=original["source"], inputs=digest(inputs), assignments=assignments,
                     schedule=[[sid, arm, digest(msg)] for sid, arm, msg in scheduled],
                     metric="all_published", primary="Codex", secondary="120B",
                     judge=direct.JUDGE, contrasts=[list(v) for v in study.CONTRASTS],
                     code={n: sha(Path("scripts")/(n+".py")) for n in CODE})
    return scheduled, signature


def prepare(out):
    original = prep.reuse(out.parent)
    payload = dict(original=original, roles=prep.collect(out, original["data"]))
    _, signature = panel(payload)
    write(out/"inputs.json", payload)
    write(out/"freeze.json", signature)


def verify(out):
    inputs = read(out/"inputs.json")
    tasks, signature = panel(inputs)
    require(read(out/"freeze.json") == signature, "Frozen request or code drift")
    return inputs, tasks, signature


def generate(out, endpoint, tokenizer, client):
    inputs, tasks, stamp = verify(out)
    original = inputs["original"]
    judge = base.judge.contract()
    require(endpoint in ("http://127.0.0.1:18253/v1", "http://127.0.0.1:18083/v1"), "Wrong endpoint")
    published = {}
    for old in original["publication"]:
        sid, arm = old["id"], {"pure": "P", "treeexpert": "R"}[old["arm"]]
        published[sid, arm] = {k: v for k, v in old.items() if k not in ("id", "arm")}
    for entry in stamp["assignments"]:
        sid = entry["id"]
        if entry["selected"] is None:
            published[sid, "L"] = published[sid, "G"] = published[sid, "R"]
    for i, (sid, arm, prompt) in enumerate(tasks, 1):
        folder = out/"checks"/arm/sid
        require(not (out/"STOP").exists(), "Stop requested")
        require(client is not None or (folder/"result.json").is_file(), "Missing replay evidence")
        old = folder/"endpoint.json"
        if not old.exists():
            write(old, endpoint)
        url = read(old)
        require(url == endpoint or ((folder/"result.json").exists() and
                                    url in ("http://127.0.0.1:18253/v1", "http://127.0.0.1:18083/v1")),
                "Unfinished request on another endpoint")
        config = dict(model=judge["model"], fixed_harmony_date=judge["fixed_harmony_date"],
                      limits=judge["limits"], api_base=url, online_reference_visible=False,
                      freeze=sha(out/"freeze.json"))
        plan = dict(configuration=config, configuration_sha256=digest(config))
        saved = base.transport.request_once(out, folder, prompt, 16384, direct.validate, plan,
                                            tokenizer, client, available=config["limits"]["request_timeout_seconds"])
        require(read(folder/"request.json")["request"] == prep.body(prompt, config["model"]),
                "Changed checker settings")
        failed = saved["status"] == "content_failure"
        published[sid, arm] = dict(status=saved["status"], failed=failed,
                                   diagnostics=[] if failed else saved["value"], sha256=sha(folder/"result.json"))
        if client is not None:
            atomic(out/"progress.json", dict(completed=i, total=len(tasks)))
    rows = original["data"]["rows"]
    write(out/"published_checks.json", [dict(id=r["id"], arm=k, **published[r["id"], k])
                                        for r in rows for k in ARMS])
    return original, published


def bind(out, original, publication):
    rows = original["data"]["rows"]
    coverage = dict(evaluated_questions=len(rows), evaluated_active_roots=sum(len(r["gt"]) for r in rows))
    source = dict(arms=list(ARMS), freeze_sha256=sha(out/"freeze.json"),
                  checks_sha256=sha(out/"published_checks.json"))
    return base.judge.bind(out/"scoring", (rows, publication, coverage, source), out/"blind_judge")


def score(original, publication, release, judgments):
    rows = {r["id"]: r for r in original["data"]["rows"]}
    details, groups = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    require(set(judgments) == {k for b in release["bindings"] for k in b["keys"]}, "Missing decisions")
    for b in release["bindings"]:
        sid, arm = b["id"], b["arm"]
        record = publication[sid, arm]
        require(record["sha256"] == b["result_sha256"]
                and [digest([sid, lines.messages(rows[sid], diag)]) for diag in record["diagnostics"]]
                == b["keys"], "Publication changed")
        values = [judgments[k] for k in b["keys"]]
        groups[arm].extend(values)
        details[arm].append(lines.original.score_row(rows[sid], record,
            [v["effective_decision"] for v in values], [v["span"] for v in values]))
    require(all([v["id"] for v in part] == list(rows) for part in details.values()), "Paper order changed")
    counts = {a: base.judge.counts(v) for a, v in groups.items()}
    return details, counts


def measure(out, endpoint, tokenizer=None, client=None):
    original, publication = generate(out, endpoint, tokenizer, client)
    cfg, release, jobs = bind(out, original, publication)
    values = dict(original["old_machine"])
    scoring = out/"scoring"
    new = [k for k in jobs if k not in values]
    for i, key in enumerate(new, 1):
        row, messages = jobs[key]
        saved = base.judge.request(out/"blind_judge", key, row, messages, cfg, endpoint, client, tokenizer)
        require(saved is not None, "Missing judge response")
        if saved["status"] == "complete":
            values[key] = saved["value"]
        else:
            require(saved["status"] == "content_failure", "Judge transport failure")
            values[key] = dict(location_status="content_failure", reason=saved["reason"], span=None,
                               effective_decision=dict(disposition="unclear", root_ids=[], source_quote="",
                                                       rationale="No usable first-round judgment."))
        if client is not None:
            atomic(scoring/"progress.json", dict(completed=i, total=len(new)))
    details, counts = score(original, publication, release, values)
    write(scoring/"details.json", details)
    write(scoring/"decisions.json", values)
    report = base.assess(dict(protocol=lines.VERSION, first_pass=counts, coverage=release["coverage"],
                              recorded_tasks={k: len(v) for k, v in details.items()},
                              provisional_scores={k: direct.step_match.summarize(v) for k, v in details.items()}))
    report.update(freeze=sha(out/"freeze.json"), checks=len(read(out/"freeze.json")["schedule"]),
                  new_judgments=len(new), reused_judgments=len(original["old_machine"]),
                  publication_sha256=sha(scoring/"publication.json"), details_sha256=sha(scoring/"details.json"))
    if report["formal_metrics_released"]:
        report["panels"] = study.comparisons(details, original["data"]["direct"])
    write(out/"readout.json", report)
    return report


def host():
    on13 = socket.gethostname().split(".")[0] == "node13"
    check = runner.node.check_host if on13 else runner.server.node
    check()
    root = runner.node.RUNS if on13 else runner.server.host.HOT/"results"
    return root/prep.NAME, on13, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "confirm", "replay"))
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        out = Path("results")/prep.NAME
        prepare(out)
    else:
        out, on13, check = host()
    _, tasks, _ = verify(out)
    if args.action in ("prepare", "verify"):
        print(len(tasks), sha(out/"freeze.json"))
        return

    def run(endpoint, tokenizer=None, client=None):
        return measure(out, endpoint, tokenizer, client)

    runner.serve_batch(args, out, run, on13, check)


if __name__ == "__main__":
    main()
