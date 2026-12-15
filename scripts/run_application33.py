"""Run the registered application check and matched location control on the original panel."""
import argparse
from pathlib import Path

from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import application33 as app, run_guidance33 as prior

base, runner, direct, prep = prior.base, prior.runner, prior.direct, prior.prep
write, require = prior.write, prior.require
URLS = {"http://127.0.0.1:18253/v1", "http://127.0.0.1:18083/v1"}


def panel(inputs):
    original, guides = inputs["original"], inputs["guides"]
    require(digest(original) == prior.PREVIOUS and digest(base.judge.contract()) == direct.JUDGE,
            "Different cases, prior checks or judge")
    data = original["data"]
    require(len(guides) == len(data["rows"]) == 33, "Incomplete interventions")
    tasks, papers = [], []
    for n, (row, items, entry) in enumerate(zip(data["rows"], data["deliveries"], guides, strict=True), 1):
        sid = row["id"]
        require(entry["id"] == sid and entry["root"] in {e["root_id"] for e in row["roots"]},
                "Unbound target")
        arms = app.prompts(row, items, entry["spec"])
        fingerprints = {k: digest(v) for k, v in arms.items()}
        require(len(set(fingerprints.values())) == 4, "Identical arms")
        papers.append(dict(id=sid, inputs=fingerprints, rule=entry["spec"]["rule"],
                           reference_target=entry["root"], guide=digest(entry["spec"])))
        for k in ("LG" if n % 2 else "GL"):
            tasks.append((sid, k, arms[k]))
    code = {n: sha(Path("scripts") / (n + ".py")) for n in (*prior.CODE, "application33", "run_application33")}
    return tasks, dict(experiment=app.NAME, inputs=digest(inputs), code=code, source=original["source"],
                       assignments=papers, prompt=digest(app.PROMPT), judge=direct.JUDGE,
                       schedule=[[sid, k, digest(msg)] for sid, k, msg in tasks], calls_per_paper_per_arm=1,
                       primary="Codex", secondary="120B", metric="all_published", primary_comparison="G-P",
                       procedure_comparison="G-L", contrasts=[list(v) for v in prior.study.CONTRASTS])


def prepare(out, edition):
    original = prep.reuse(out.parent)
    data = original["data"]
    reviews = [app.reviewed(out, data, j, edition) for j in (1, 2, 3)]
    guides = []
    for i, row in enumerate(data["rows"]):
        specs, targets, _ = reviews[i % 3]
        guides.append(dict(id=row["id"], spec=specs[str(i+1)], root=targets[str(i+1)]))
    sources = {str(p.relative_to(out)): sha(p) for folder in ["author", *[f"v{j}" for j in range(1, edition+1)]]
               for p in sorted((out/folder).rglob("*.json"))}
    inputs = dict(original=original, guides=guides, reviews=[r[2] for r in reviews], sources=sources)
    _, stamp = panel(inputs)
    write(out/"inputs.json", inputs)
    write(out/"freeze.json", stamp)


def verify(out):
    inputs = read(out/"inputs.json")
    tasks, stamp = panel(inputs)
    require(read(out/"freeze.json") == stamp, "Frozen configuration drift")
    return inputs, tasks, stamp


def check(out, endpoint, tokenizer, client):
    inputs, tasks, stamp = verify(out)
    original = inputs["original"]
    require(endpoint in URLS, "Unknown endpoint")
    old_arms = dict(pure="P", treeexpert="R")
    published = {(r["id"], old_arms[r["arm"]]): {k: v for k, v in r.items() if k not in ("arm", "id")}
                 for r in original["publication"]}
    contract = base.judge.contract()
    freeze = sha(out/"freeze.json")
    for n, (sid, arm, prompt) in enumerate(tasks, 1):
        path = out/"checks"/arm/sid
        require(not (out/"STOP").exists(), "Stopped")
        cached = (path/"result.json").exists()
        require(client is not None or cached, "No original for replay")
        route = path/"endpoint.json"
        if not cached:
            write(route, endpoint)
        url = read(route)
        require(url in URLS, "Unknown original endpoint")
        config = dict(model=contract["model"], fixed_harmony_date=contract["fixed_harmony_date"],
                      limits=contract["limits"], api_base=url, online_reference_visible=False, freeze=freeze)
        plan = dict(configuration=config, configuration_sha256=digest(config))
        result = base.transport.request_once(out, path, prompt, 16384, direct.validate, plan,
                                             tokenizer, client, available=config["limits"]["request_timeout_seconds"])
        require(read(path/"request.json")["request"] == prep.body(prompt, contract["model"])
                and result["input_sha256"] == digest(prompt) and not result["resampled"]
                and result["status"] in ("complete", "content_failure"), "Different first check")
        failed = result["status"] == "content_failure"
        published[sid, arm] = dict(diagnostics=[] if failed else result["value"], failed=failed,
                                   status=result["status"], sha256=sha(path/"result.json"))
        if client is not None:
            atomic(out/"progress.json", dict(completed=n, total=len(tasks)))
    write(out/"published_checks.json", [dict(id=r["id"], arm=k, **published[r["id"], k])
                                        for r in stamp["assignments"] for k in prior.ARMS])
    return original, published


def measure(out, endpoint, tokenizer=None, client=None):
    original, publication = check(out, endpoint, tokenizer, client)
    cfg, release, jobs = prior.bind(out, original, publication)
    values = dict(original["old_machine"])
    new = [k for k in jobs if k not in values]
    for n, key in enumerate(new, 1):
        require(client is None or not (out/"STOP").exists(), "Stopped before next judgment")
        row, messages = jobs[key]
        saved = base.judge.request(out/"blind_judge", key, row, messages, cfg, endpoint, client, tokenizer)
        require(saved and saved["status"] in ("complete", "content_failure"), "Missing judgment")
        values[key] = saved["value"] if saved["status"] == "complete" else dict(
            location_status="content_failure", reason=saved["reason"], span=None,
            effective_decision=dict(disposition="unclear", root_ids=[], source_quote="",
                                    rationale="No usable first-round judgment."))
        if client is not None:
            atomic(out/"scoring/progress.json", dict(completed=n, total=len(new)))
    details, counts = prior.score(original, publication, release, values)
    write(out/"scoring/decisions.json", values)
    write(out/"scoring/details.json", details)
    report = base.assess(dict(protocol=prior.lines.VERSION, first_pass=counts, coverage=release["coverage"],
                              recorded_tasks={k: len(v) for k, v in details.items()},
                              provisional_scores={k: direct.step_match.summarize(v) for k, v in details.items()}))
    report.update(freeze=sha(out/"freeze.json"), new=len(new), reused=len(original["old_machine"]),
                  details=digest(details), decisions=digest(values), publication=digest(release))
    if report["formal_metrics_released"]:
        report["panels"] = prior.study.comparisons(details, original["data"]["direct"])
    write(out/"readout.json", report)
    return report


def host():
    parent, on13, check_host = prior.host()
    return parent.parent/app.NAME, on13, check_host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "confirm", "replay"))
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--edition", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        out = app.ROOT
        prepare(out, args.edition)
    else:
        out, on13, check_host = host()
    _, tasks, _ = verify(out)
    if args.action in ("prepare", "verify"):
        print(len(tasks), sha(out/"freeze.json"))
        return
    runner.serve_batch(args, out, lambda *args: measure(out, *args), on13, check_host)


if __name__ == "__main__":
    main()
