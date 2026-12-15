"""Frozen single-pass multi-position comparison, including the original L and N controls."""
import argparse
from pathlib import Path

from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import multi_position33 as study

old, single, direct = study.old, study.single, study.direct
require, write, base, runner = direct.require, direct.write, old.base, old.runner
ARMS = ("N", "L", "U", "V")
CONTRASTS = ("V-U", "V-L", "U-N", "L-N")


def comparison_inputs():
    parent = old.ROOT
    sig, data, plain, _, codex, _ = single.packets(parent)
    _, _, result = single.score(parent, 2)
    require(sha(parent/"codex/results.json") == study.SOURCE and result == read(parent/"codex/results.json")
            and result["codex"] == sig and result["supplemental"], "Prior grades not reproducible")
    machine = read(parent/"scoring/decisions.json")
    def select(values):
        return [values[i-1] for i in study.PAPERS]
    selected = {k: select(data[k]) for k in ("rows","parent_requests","controls","targets","previous")}
    ids = {r["id"] for r in selected["rows"]}
    keys = {k for b in read(parent/"scoring/publication.json")["bindings"] if b["id"] in ids for k in b["keys"]}
    return dict(selected, numbers=list(study.PAPERS), controls_no_rules=select(plain),
                codex={k: codex[k] for k in keys}, machine={k: machine[k] for k in keys},
                prior_rows=select(result["rows"]))


def totals(inputs):
    return dict(evaluated_questions=len(inputs["rows"]), evaluated_active_roots=sum(len(r["gt"]) for r in inputs["rows"]))


def panel(inputs):
    require(digest(base.judge.contract()) == direct.JUDGE and inputs["numbers"] == list(study.PAPERS)
            and [v["i"] for v in inputs["prior_rows"]] == inputs["numbers"]
            and totals(inputs) == dict(evaluated_questions=32, evaluated_active_roots=105), "Different panel")
    tasks, assignments = [], []
    for i, (row, req, spec, target) in enumerate(zip(inputs["rows"], inputs["parent_requests"],
                                                     inputs["links"], inputs["targets"], strict=True)):
        sid = row["id"]
        known = {v["root_id"] for v in row["roots"]}
        require(target in known and all(len(g["ids"]) == len(g["roots"]) and set(g["roots"]) <= known
                                        for g in spec), "Unknown private targets")
        pair = study.prompts(req, spec)
        for arm in ("UV" if inputs["numbers"][i] % 2 else "VU"):
            require(old.experiment.prep.body(pair[arm], base.judge.contract()["model"]) ==
                    dict(req, messages=pair[arm]), "Model parameters changed")
            tasks.append((sid, arm, pair[arm]))
        assignments.append(dict(i=inputs["numbers"][i], id=sid, locations=len(spec), rules=sum(len(g["ids"]) for g in spec),
                                links=digest(spec), U=digest(pair["U"]), V=digest(pair["V"])))
    modules = [Path(__file__), *[Path(m.__file__) for m in
               (study, old, single, study.app, direct, runner, lines, old.experiment)]]
    stamp = dict(experiment=study.NAME, batch=study.RUN.name, parent=study.SOURCE, inputs=digest(inputs),
                 code={p.name: sha(p) for p in modules}, protocol=direct.JUDGE,
                 assignments=assignments, prompt=digest(study.PROMPT), schedule=[[i,k] for i,k,_ in tasks],
                 arms=list(ARMS), contrasts=list(CONTRASTS), primary="V-U", comparison="V-L",
                 metric="all_published", judges=["Codex", "120B"], calls_per_paper_per_arm=1,
                 subsets=["all", "at_least_two_locations"], samples=len(tasks))
    return tasks, stamp


def prepare():
    inputs = comparison_inputs()
    inputs["links"], inputs["receipts"] = study.reviewed()
    _, stamp = panel(inputs)
    write(study.RUN/"inputs.json", inputs)
    write(study.RUN/"freeze.json", stamp)


def verify(out):
    inputs = read(out/"inputs.json")
    tasks, stamp = panel(inputs)
    require(stamp == read(out/"freeze.json"), "Unregistered inputs or code")
    return inputs, tasks


def panels(details, inputs):
    """Full paired scores, plus the subset on which more than one passage could be supplied."""
    multiple = [i for i, g in enumerate(inputs["links"]) if len(g) > 1]
    result = {}
    for name, inds in (("all", list(range(len(inputs["rows"])))), ("at_least_two_locations", multiple)):
        require(inds, "No eligible positions")
        scores, contrasts = {}, {}
        for pair in CONTRASTS:
            right, left = pair.split("-")
            panel = direct.score_panel(dict(pure=details[left], treeexpert=details[right]), inds)
            raw = panel.pop("scores")
            scores[left], scores[right] = raw["pure"], raw["treeexpert"]
            contrasts[pair] = panel
        result[name] = dict(papers=[inputs["numbers"][i] for i in inds], scores=scores, comparisons=contrasts)
    return result


def grade(inputs, records, judgments, judge):
    details, counts = {}, {}
    for arm in ARMS:
        group = [records[r["id"], arm] for r in inputs["rows"]]
        details[arm], counts[arm] = old.grade(inputs, group, judgments, judge)
        if arm in ("N", "L"):
            require(all(old.parent.summary.paper(h) == p[judge][arm]
                        for h,p in zip(details[arm], inputs["prior_rows"], strict=True)), "Old arm drift")
    report = base.assess(dict(protocol=lines.VERSION, first_pass=counts,
                              coverage=totals(inputs),
                              recorded_tasks={a: len(v) for a,v in details.items()},
                              provisional_scores={a: direct.step_match.summarize(v) for a,v in details.items()}))
    if report["formal_metrics_released"]:
        report["panels"] = panels(details, inputs)
        require(report["scores"] == report["panels"]["all"]["scores"], "Denominator changed")
    return details, report


def check(out, inputs, tasks, endpoint, tokenizer, client):
    cfg = base.judge.contract()
    require(endpoint in old.experiment.URLS, "Unverified service")
    config = dict(model=cfg["model"], fixed_harmony_date=cfg["fixed_harmony_date"], limits=cfg["limits"],
                  api_base=endpoint, online_reference_visible=False, freeze=sha(out/"freeze.json"))
    plan = dict(configuration=config, configuration_sha256=digest(config))
    records = {(v["id"],v["arm"]): v for v in inputs["controls_no_rules"] + inputs["controls"]}
    for n, (sid, arm, msg) in enumerate(tasks, 1):
        path = out/"checks"/arm/sid
        require(not (out/"STOP").exists() and (client is not None or (path/"result.json").exists()),
                "Stopped or missing check")
        if not (path/"result.json").exists():
            write(path/"endpoint.json", endpoint)
        require(read(path/"endpoint.json") in old.experiment.URLS, "Unregistered endpoint")
        result = base.transport.request_once(out, path, msg, 16384, direct.validate, plan, tokenizer, client,
                                             available=cfg["limits"]["request_timeout_seconds"])
        require(read(path/"request.json")["request"] == old.experiment.prep.body(msg, cfg["model"])
                and result["input_sha256"] == digest(msg) and not result["resampled"]
                and result["status"] in ("complete", "content_failure"), "Changed checker request")
        records[sid, arm] = dict(id=sid, arm=arm, diagnostics=result["value"] or [], status=result["status"],
                                 failed=result["status"] == "content_failure", sha256=sha(path/"result.json"))
        if client is not None:
            atomic(out/"progress.json", dict(completed=n, total=len(tasks)))
    write(out/"published_checks.json", [records[r["id"], a] for r in inputs["rows"] for a in ARMS])
    return records


def measure(out, endpoint, tokenizer=None, client=None):
    inputs, tasks = verify(out)
    records = check(out, inputs, tasks, endpoint, tokenizer, client)
    source = dict(arms=list(ARMS), freeze_sha256=sha(out/"freeze.json"),
                  checks_sha256=sha(out/"published_checks.json"))
    coverage = totals(inputs)
    cfg, release, jobs = base.judge.bind(out/"scoring", (inputs["rows"], records, coverage, source),
                                        out/"blind_judge")
    values = dict(inputs["machine"])
    new = [k for k in jobs if k not in values]
    for n, key in enumerate(new, 1):
        require(not (out/"STOP").exists(), "Stopped before next judgment")
        row, messages = jobs[key]
        saved = base.judge.request(out/"blind_judge", key, row, messages, cfg, endpoint, client, tokenizer)
        require(saved and saved["status"] in ("complete", "content_failure"), "Missing judgment")
        values[key] = saved["value"] if saved["status"] == "complete" else dict(
            location_status="content_failure", reason=saved["reason"], span=None,
            effective_decision=dict(disposition="unclear", root_ids=[], source_quote="",
                                    rationale="No usable first-round judgment."))
        if client is not None:
            atomic(out/"scoring/progress.json", dict(completed=n, total=len(new)))
    require(values.keys() == jobs.keys(), "Unbound grades")
    details, report = grade(inputs, records, values, "machine")
    write(out/"scoring/decisions.json", values)
    write(out/"scoring/details.json", details)
    report.update(freeze=source["freeze_sha256"], new=len(new), reused=len(inputs["machine"]),
                  details=digest(details), decisions=digest(values), publication=digest(release))
    write(out/"readout.json", report)
    return report


def host():
    parent, on13, check_host = old.host()
    return parent.parent/study.NAME/study.RUN.name, on13, check_host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify", "run", "confirm", "replay"])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        out = study.RUN
    else:
        out, on13, check_host = host()
    _, tasks = verify(out)
    if args.action in ("prepare", "verify"):
        print(len(tasks), sha(out/"freeze.json"))
        return
    runner.serve_batch(args, out, lambda *a: measure(out, *a), on13, check_host)


if __name__ == "__main__":
    main()
