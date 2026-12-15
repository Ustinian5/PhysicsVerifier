"""Blind all newly published diagnoses, then replay both six-arm scores on the server.

export and validate need only the frozen inputs and published checks. Each reviewer
can use validate --part N with only codex/N/{packet,decisions}.json. The complete
validate step rebinds every decision to the frozen solution and the publication.
"""
import argparse
from pathlib import Path

from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import digest, read, sha
from scripts import audit_guidance33 as blind, auto_position33 as study
from scripts import report_guidance33 as summary, run_auto_position33 as run

require, write, load = study.require, study.direct.write, study.multi.app.load
FILES = ("details", "readout", "results")
ARMS = study.ARMS


def corpus(out):
    """Rebuild the judge inputs from the publication, without opening any judge output."""
    panel = run.verify(out)
    rows = load(out/"labels.json")
    assignments = load(out/"assignments.json")
    checks = load(out/"published_checks.json")
    release = load(out/"scoring/publication.json")
    ids = [r["id"] for r in rows]
    require(digest(rows) == run.LABELS and len(set(ids)) == len(rows) == 33
            and [p["id"] for p in panel] == [a["id"] for a in assignments] == ids
            and all(study.core(p["public"]) == study.core(r) for p, r in zip(panel, rows, strict=True)),
            "Different papers, labels or assignments")
    records = {(c["id"], c["arm"]): c for c in checks}
    require(len(records) == len(checks) and list(records) == [(sid, a) for sid in ids for a in ARMS],
            "Missing, repeated or reordered check")
    jobs, bindings = {}, []
    for row, assigned in zip(rows, assignments, strict=True):
        sid = row["id"]
        require(set(assigned["inputs"]) == set(ARMS), "Wrong assigned arms")
        shared = {}
        for arm in ARMS:
            record = records[sid, arm]
            failed = record["status"] == "content_failure"
            require(record["status"] in ("complete", "content_failure") and record["failed"] is failed
                    and isinstance(record["diagnostics"], list) and not (failed and record["diagnostics"]),
                    "Invalid publication status")
            output = dict(record, arm=None)
            require(shared.setdefault(assigned["inputs"][arm], output) == output,
                    "Identical requests have different publications")
            keys = []
            for diagnosis in record["diagnostics"]:
                msg = lines.messages(row, diagnosis)
                key = digest([sid, msg])
                jobs[key] = (sid, msg)
                keys.append(key)
            bindings.append(dict(id=sid, arm=arm, result_sha256=record["sha256"], keys=keys))
    coverage = dict(evaluated_questions=33, evaluated_active_roots=109)
    require(release == dict(source=run.source(out), protocol_sha256=study.direct.JUDGE,
                            coverage=coverage, bindings=bindings), "Unbound judge input or source")
    return rows, assignments, records, release, jobs


def decision(row, key, value):
    try:
        item = lines.validate(row, value)
    except ValueError as exc:
        raise ValueError(f"{key} {exc}") from exc
    require(item["location_status"] in ("located", "no_passage"), "Invalid evidence " + key)
    return item


def review(folder, packet):
    answers = load(folder/"decisions.json")
    keys = {k for group in packet["papers"] for k in group["diagnoses"]}
    require(isinstance(answers, dict) and answers.keys() == keys, "Missing or swapped judgments")
    return answers


def validate_part(folder):
    """Reviewer-side schema and line check. Only read this reviewer's two files."""
    packet = load(folder/"packet.json")
    answers = review(folder, packet)
    for group in packet["papers"]:
        paper = group["paper"]
        text = "".join(line+"\n" for _, line in paper["numbered_student_solution"])
        row = dict(prediction=text, roots=paper["active_reference_roots"])
        for key in group["diagnoses"]:
            decision(row, key, answers[key])
    return len(answers)


def packets(out, export=False):
    rows, assignments, records, release, jobs = corpus(out)
    # Fresh aliases prevent cross-linking to earlier reviews or machine job IDs.
    seed = digest(release)
    aliases = {digest(["codex", seed, key]): key for key in jobs}
    require(len({a[:10] for a in aliases}) == len(jobs), "Ambiguous review ID")
    shuffled = {a: jobs[key] for a, key in aliases.items()}
    parts, receipts = [], []
    for j, packet in enumerate(blind.packets(dict(old_codex={}), shuffled), 1):
        folder = out/"codex"/str(j)
        path = folder/"packet.json"
        if export:
            write(path, packet)
            print(j, len(packet["papers"]), sum(len(p["diagnoses"]) for p in packet["papers"]))
            continue
        require(load(path) == packet, "Changed blind packet")
        parts.append(review(folder, packet))
        receipts.append(dict(packet=sha(path), decisions=sha(folder/"decisions.json")))
    if export:
        return
    by_id = {r["id"]: r for r in rows}
    checked = {}
    for alias, value in blind.prior.combine(parts, aliases.keys()).items():
        key = aliases[alias]
        checked[key] = decision(by_id[jobs[key][0]], alias[:10], value)
    code = {Path(m.__file__).name: sha(m.__file__) for m in (blind, blind.prior, summary, run, study, lines)}
    sig = digest([sha(__file__), code, release, receipts, digest(checked)])
    return sig, rows, assignments, records, release, checked, receipts


def released(report, details):
    if not report["formal_metrics_released"]:
        return None
    panels, scores = report["panels"], {}
    for arm in ARMS:
        counts = study.direct.step_match.summarize(details[arm])
        require(counts["all_published"] == panels["scores"][arm], "Changed score denominator")
        scores[arm] = {**counts["all_published"], **{k: counts[k] for k in
                       ("hits", "published", "gt", "questions", "failed", "unlocatable")}}
    return dict(panels, scores=scores)


def score(out, launch):
    sig, rows, assignments, records, release, checked, receipts = packets(out)
    folder = f"attempts/{launch}"
    freeze = sha(out/"freeze.json")
    cfg = study.direct.base.judge.contract()
    deployment = read(out/folder/"deployment.json")
    accepted = read(out/folder/"disconnect_acceptance.json")
    require(read(out/folder/"exit.json")["code"] == 0 and accepted["passed"]
            and accepted["configuration_sha256"] == deployment["configuration_sha256"] == freeze
            and read(out/folder/"replay.json") == dict(freeze=freeze, result=sha(out/"readout.json"))
            and deployment["model"] == cfg["model"] and deployment["fixed_date"] == cfg["fixed_harmony_date"]
            and not read(out/folder/"release.json")["owned_gpu_pids"], "Incomplete launch or replay")
    machine = run.verified_report(out)
    secondary = load(out/"scoring/details.json")
    require(machine == load(out/"readout.json") and load(out/"scoring/decisions.json").keys() == checked.keys(),
            "Different machine judgments or readout")
    primary, report = run.grade(rows, records, checked, assignments)
    require(report["formal_metrics_released"], "Unreleased Codex grades")
    for arm in ARMS:
        for x, y in zip(primary[arm], secondary[arm], strict=True):
            require(all(x[k] == y[k] for k in ("id", "gt", "published", "failed")), "Different denominators")
    first, second = released(report, primary), released(machine, secondary)
    papers = []
    for i, assigned in enumerate(assignments):
        papers.append(dict(i=i+1, id=assigned["id"], roots=len(rows[i]["gt"]),
                           locations=assigned["locations"], generic=assigned["generic"],
                           codex={a: summary.paper(primary[a][i]) for a in ARMS},
                           machine={a: summary.paper(secondary[a][i]) for a in ARMS} if second else None))
    files = ["freeze.json", "public.json", "labels.json", "locations.json", "assignments.json", "published_checks.json",
             "scoring/publication.json", "readout.json", "scoring/details.json", "scoring/decisions.json",
             *[folder+"/"+f+".json" for f in ("disconnect_acceptance", "deployment", "exit", "replay", "release")]]
    unique_checks = sum(len(set(a["inputs"].values())) for a in assignments)
    locators = read(out/"locations.json")
    positions = {kind: dict(total=sum(p[key] for p in papers), papers=sum(p[key] > 0 for p in papers),
                            failures=sum(x["status"] == "content_failure" for x in locators if x["kind"] == kind))
                 for kind, key in (("expert", "locations"), ("generic", "generic"))}
    result = dict(experiment=run.NAME, date="2026-12-15", checker="GPT-OSS-120B medium",
                  developer_panel=True, parent=study.multi.NAME, public_sha256=study.PUBLIC_SHA,
                  arms=dict(plain="纯首检", empty="多位置提示，位置为空", rules="仅给专家规则",
                            generic="仅给通用定位原句", locations="仅给按规则定位的原句",
                            linked="按规则定位的原句、完整规则包及对应编号"),
                  design="规则预配使用过标注。两路自动定位互相独立，首检使用新会话。全卷均有错。",
                  metric="以全部发布诊断和全部有效根因计算整卷步骤 micro F1，按题族配对。",
                  primary_contrast=study.PRIMARY, paired_families=len(papers), roots=sum(p["roots"] for p in papers),
                  locator_requests=len(locators), positions=positions, check_conditions=len(records), new_checks=unique_checks,
                  shared_checks=len(records)-unique_checks, new_judgments=len(checked), reused_judgments=0,
                  primary_judge="Codex", supplemental_judge="120B", human_gold=False,
                  primary=first, supplemental=second, rows=papers, codex=sig, sha256={f: sha(out/f) for f in files})
    report.update(configuration=sig, receipts=receipts, judgments=digest(checked), details=digest(primary),
                  publication=digest(release), new=len(checked), reused=0)
    return primary, report, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "validate", "codex", "confirm", "replay"])
    parser.add_argument("--part", type=int, choices=range(1, blind.N+1))
    parser.add_argument("--launch", type=int, default=1)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--stage", choices=["codex"])
    args = parser.parse_args()
    if args.part is not None:
        if args.action != "validate":
            parser.error("--part requires validate")
        print(validate_part(run.ROOT/"codex"/str(args.part)))
        return
    if args.action == "export":
        return packets(run.ROOT, export=True)
    if args.action == "validate":
        print(packets(run.ROOT)[0])
        return
    if args.action == "replay":
        folder = run.ROOT/"codex"
        attempt = folder/"attempts"/str(args.attempt)
        receipt = read(attempt/"receipt.json")
        for name, result in zip(FILES, score(run.ROOT, args.launch), strict=True):
            path = folder/(name+".json")
            require(load(path) == result and sha(path) == receipt[name], "Replay mismatch")
        accepted = read(attempt/"disconnect_acceptance.json")
        require(read(attempt/"exit.json")["code"] == 0 and accepted["passed"]
                and accepted["configuration_sha256"] == receipt["configuration"] == read(folder/"results.json")["codex"],
                "Incomplete CPU receipt")
        print(sha(folder/"results.json"))
        return
    out, _, check = run.host()
    folder = out/"codex"
    signature = packets(out)[0]

    def publish(attempt):
        results = score(out, args.launch)
        require(results[-1]["codex"] == signature == packets(out)[0], "Changed scoring inputs")
        receipt = {}
        for name, result in zip(FILES, results, strict=True):
            path = folder/(name+".json")
            write(path, result)
            receipt[name] = sha(path)
        write(attempt/"receipt.json", dict(configuration=signature, **receipt))

    run.runner.detached(folder, args.attempt, signature, publish, args.action == "confirm", check_host=check)


if __name__ == "__main__":
    main()
