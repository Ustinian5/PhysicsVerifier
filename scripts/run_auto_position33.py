"""Freeze the public projection, locate, seal six one-pass checks, then blind-grade.

Prepare locally, transfer only the three input files. On the execution node use
run and confirm in separate SSH sessions. No key or previous grades are needed.
"""
import argparse
from functools import partial
from pathlib import Path

from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import auto_position33 as study

direct, require = study.direct, study.require
base, runner, write = direct.base, direct.runner, direct.write
NAME = "auto_position33_20261215"
ROOT = Path("results") / NAME
ARMS = study.ARMS
LABELS = "1fbad007855894600599a79f3df5aac2d49e38e3a9469e59442661ad4d80f3be"
LABEL_FILE = "02e0dcec97d317e11a70d52cebf76c8897651471a13fa962a31a354b391c0f5a"
URLS = study.prior.run.old.experiment.URLS
KINDS = ("expert", "generic")


def locators(panel):
    for p in panel:
        requests = study.locators(p["public"])
        for kind in (KINDS if p["i"] % 2 else KINDS[::-1]):
            yield p["id"], kind, requests[kind], partial(study.validate, p["public"], kind)


def stamp(panel):
    require(digest(panel) == study.PUBLIC_SHA and digest(base.judge.contract()) == direct.JUDGE,
            "Changed public panel or judge")
    modules = [Path(__file__)] + [Path(m.__file__) for m in (
        study, study.multi, study.multi.app, study.multi.app.prior, study.prep, direct, runner,
        base.transport, base.judge, lines)]
    return dict(name=NAME, code={p.name: sha(p) for p in modules}, public=digest(panel), labels=LABELS,
                locators=[[sid, k, digest(req)] for sid, k, req, _ in locators(panel)],
                plain=digest(direct.english.STEP_DIRECT), common=digest(study.multi.PROMPT),
                arms=list(ARMS), contrasts=list(study.CONTRASTS), primary=study.PRIMARY,
                metric="all_published", schedule="rotate_left_by_paper_index_from_zero",
                share="identical_messages_this_paper_only", checker_calls_per_arm=1,
                checker=study.prep.body([], base.judge.contract()["model"]),
                judges=["Codex", "120B"], protocol=direct.JUDGE, papers=33, roots=109)


def prepare():
    panel = study.public_panel()
    rows = read(study.multi.RUN/"inputs.json")["rows"]
    rows.insert(26, read(study.fix.ROOT/"inputs.json")["row"])
    require(digest(rows) == LABELS and all(r["id"] == p["id"] and study.core(r) == study.core(p["public"])
            for r, p in zip(rows, panel, strict=True)), "Wrong scoring file")
    write(ROOT/"public.json", panel)
    write(ROOT/"labels.json", rows)
    write(ROOT/"freeze.json", stamp(panel))


def verify(out):
    panel = read(out/"public.json")
    require(stamp(panel) == read(out/"freeze.json"), "Frozen protocol changed")
    return panel


def source(out):
    return dict(arms=list(ARMS), freeze_sha256=sha(out/"freeze.json"),
                assignments_sha256=sha(out/"assignments.json"),
                checks_sha256=sha(out/"published_checks.json"))


def receipt(folder, messages, validator, config, limit):
    """Recheck the wire input and results also when absolute server paths were copied."""
    saved = read(folder/"result.json")
    files = {Path(f).name: h for f, h in saved["files"].items()}
    require(set(files) == {"request.json", "raw.json", "response.json", "request_budget.json"}
            and all(sha(folder/f) == h for f, h in files.items()), "Incomplete evidence")
    request, raw, answer = (read(folder/f) for f in ("request.json", "raw.json", "response.json"))
    expected = dict(study.prep.body(messages, config["model"]), max_tokens=limit)
    require(request["request"] == expected and request["request_sha256"] == base.transport.base.r.sha256_value(expected)
            and saved["input_sha256"] == digest(messages) and saved["configuration_sha256"] == digest(config)
            and saved["binding"] == digest([messages, limit, digest(config)]) and not saved["resampled"]
            and answer["http_status"] == 200 and answer["raw_sse_sha256"] == files["raw.json"]
            and answer["model_ids"] == [raw["model"]] == [config["model"]]
            and saved["usage"] == raw["usage"] and saved["effective_input"]["sha256"] == digest(raw["prompt_token_ids"]),
            "Input, response or service changed")
    if saved["status"] == "complete":
        require(not answer.get("error") and
                validator(base.transport.base.r.parse_json(answer["content"])) == saved["value"], "Result changed")
    else:
        require(saved["status"] == "content_failure" and saved["value"] is None and saved["reason"],
                "Invalid failure record")
        if not answer.get("error"):
            try:
                validator(base.transport.base.r.parse_json(answer["content"]))
            except (ValueError, TypeError, KeyError) as exc:
                require(saved["reason"] == type(exc).__name__+": "+str(exc), "Failure changed")
            else:
                raise ValueError("Unexpected rejection")
    return saved


def call(out, folder, msg, validator, runtime):
    endpoint, tokenizer, client = runtime
    route = folder/"endpoint.json"
    if route.exists():
        endpoint = read(route)
    require(endpoint in URLS and not (out/"STOP").exists(), "Unregistered service or stop request")
    cfg = base.judge.contract()
    config = dict(model=cfg["model"], fixed_harmony_date=cfg["fixed_harmony_date"], limits=cfg["limits"],
                  api_base=endpoint, online_reference_visible=False, freeze=sha(out/"freeze.json"))
    if client is not None:
        write(route, endpoint)
        plan = dict(configuration=config, configuration_sha256=digest(config))
        base.transport.request_once(out, folder, msg, 16384, validator, plan, tokenizer, client,
                                    available=config["limits"]["request_timeout_seconds"])
    return receipt(folder, msg, validator, config, 16384)


def seal(path, value, online):
    if online:
        write(path, value)
    require(read(path) == value, "Sealed file changed: "+str(path))


def staged(out, panel, runtime):
    """No access to scoring rows. Bind every location before sending the first check."""
    online = runtime[2] is not None
    selected, manifest = {}, []
    for n, (sid, k, msg, validator) in enumerate(locators(panel), 1):
        path = out/"locators"/k/sid
        result = call(out, path, msg, validator, runtime)
        selected[sid, k] = result["value"]
        manifest.append(dict(id=sid, kind=k, status=result["status"], sha256=sha(path/"result.json")))
        if online:
            atomic(out/"progress.json", dict(stage="locators", completed=n, total=66))
    seal(out/"locations.json", manifest, online)
    tasks, assignments = [], []
    for i, p in enumerate(panel):
        sid = p["id"]
        prompts = study.checks(p["public"], selected[sid, "expert"], selected[sid, "generic"])
        entry = study.assignment(sid, prompts)
        order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
        seen, owners = {}, {}
        for arm in order:
            h = entry["inputs"][arm]
            if h not in seen:
                tasks.append((sid, arm, prompts[arm]))
                seen[h] = arm
            owners[arm] = seen[h]
            require(prompts[arm] == prompts[owners[arm]], "Non-identical reuse")
        assignments.append(dict(entry, owners=owners))
    seal(out/"assignments.json", assignments, online)
    outputs = {}
    for n, (sid, arm, msg) in enumerate(tasks, 1):
        path = out/"checks"/arm/sid
        r = call(out, path, msg, direct.validate, runtime)
        outputs[sid, arm] = dict(id=sid, diagnostics=r["value"] or [], status=r["status"],
                                 failed=r["status"] == "content_failure", sha256=sha(path/"result.json"))
        if online:
            atomic(out/"progress.json", dict(stage="checks", completed=n, total=len(tasks)))
    published = [dict(outputs[a["id"], a["owners"][arm]], arm=arm) for a in assignments for arm in ARMS]
    require(len(published) == 198, "Incomplete panel")
    seal(out/"published_checks.json", published, online)
    return {(r["id"], r["arm"]): r for r in published}


def replay_checks(out):
    return staged(out, verify(out), (None, None, None))


def grade(rows, records, judgments, assignments):
    require(digest(rows) == LABELS and len(records) == 198, "Wrong scoring panel")
    details, counts = {}, {}
    for arm in ARMS:
        used, details[arm] = [], []
        for row in rows:
            item = records[row["id"], arm]
            group = [judgments[digest([row["id"], lines.messages(row, d)])] for d in item["diagnostics"]]
            used.extend(group)
            details[arm].append(lines.original.score_row(row, item, [v["effective_decision"] for v in group],
                                                         [v["span"] for v in group]))
        counts[arm] = base.judge.counts(used)
    report = base.assess(dict(protocol=lines.VERSION, coverage=study.prior.run.totals(dict(rows=rows)),
                              first_pass=counts, recorded_tasks={a: len(v) for a, v in details.items()},
                              provisional_scores={a: direct.step_match.summarize(v) for a, v in details.items()}))
    if report["formal_metrics_released"]:
        report["panels"] = study.comparisons(details, assignments)
    return details, report


def measure(out, endpoint, tokenizer=None, client=None):
    online = client is not None
    records = staged(out, verify(out), (endpoint, tokenizer, client))
    rows = read(out/"labels.json")
    require(digest(rows) == LABELS, "Scoring key changed")
    coverage = study.prior.run.totals(dict(rows=rows))
    shared, scores = out/"blind_judge", out/"scoring"
    if not online:
        require((scores/"publication.json").is_file() and (shared/"protocol.json").is_file(), "No publication")
    cfg, release, jobs = base.judge.bind(scores, (rows, records, coverage, source(out)), shared)
    values = {}
    for n, key in enumerate(sorted(jobs), 1):
        require(not (out/"STOP").exists(), "Stopped before next judgment")
        row, msg = jobs[key]
        if online:
            base.judge.request(shared, key, row, msg, cfg, endpoint, client, tokenizer)
        folder = shared/"judgments"/key
        route = read(folder/"transport.json")["api_base"]
        require(route in URLS, "Unverified judge")
        saved = receipt(folder, msg, partial(lines.validate, row), dict(cfg, api_base=route), cfg["max_tokens"])
        values[key] = saved["value"] if saved["status"] == "complete" else dict(
            location_status="content_failure", reason=saved["reason"], span=None,
            effective_decision=dict(disposition="unclear", root_ids=[], source_quote="",
                                    rationale="No usable first-round judgment."))
        if online:
            atomic(scores/"progress.json", dict(completed=n, total=len(jobs)))
    details, report = grade(rows, records, values, read(out/"assignments.json"))
    report.update(freeze=sha(out/"freeze.json"), new=len(jobs), reused=0, details=digest(details),
                  decisions=digest(values), publication=digest(release))
    seal(scores/"decisions.json", values, online)
    seal(scores/"details.json", details, online)
    seal(out/"readout.json", report, online)
    return report


def verified_report(out):
    return measure(out, None)


def host():
    parent, on13, check = study.prior.run.old.host()
    return parent.parent/NAME, on13, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify", "run", "confirm", "replay"])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        out = ROOT
    else:
        out, on13, check_host = host()
    panel = verify(out)
    require(sha(out/"labels.json") == LABEL_FILE, "Label file changed")
    if args.action in ("prepare", "verify"):
        print(len(panel), sha(out/"freeze.json"))
        return
    runner.serve_batch(args, out, lambda *a: measure(out, *a), on13, check_host)


if __name__ == "__main__":
    main()
