"""Audit both actual requests, export arm-blind packets and replay the paired comparisons."""
import argparse
from pathlib import Path

from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import digest, read, sha
from scripts import complete_multi_position33 as corrected, run_multi_position33 as run

study, blind, write, require = run.study, run.single.blind, run.write, run.require
FILES = ("details", "readout", "machine_details", "machine_readout", "results")
REPLACEMENT = "0176ddda1a29248b8f6b16628cae9a8d910e4ed7f3d47be8e8181dd346b11e4e"


def inspect_batch(out, inputs, tasks):
    checks = read(out/"published_checks.json")
    records = {(v["id"], v["arm"]): v for v in checks}
    idx = {v["id"]: v for v in inputs["rows"]}
    release = read(out/"scoring/publication.json")
    source = dict(arms=list(run.ARMS), freeze_sha256=sha(out/"freeze.json"),
                  checks_sha256=sha(out/"published_checks.json"))
    require(release["source"] == source and release["protocol_sha256"] == run.direct.JUDGE
            and release["coverage"] == run.totals(inputs)
            and len(checks) == len(records) == len(idx)*4
            and list(records) == [(sid, a) for sid in idx for a in run.ARMS], "Wrong checks")
    controls = inputs["controls"]+inputs["controls_no_rules"]
    for item in controls:
        require(records[item["id"], item["arm"]] == item, "Control changed")
    for sid, arm, msg in tasks:
        path = out/"checks"/arm/sid
        saved = read(path/"result.json")
        raw = read(path/"raw.json")
        body = run.old.experiment.prep.body(msg, run.base.judge.contract()["model"])
        require(read(path/"request.json")["request"] == body and raw["model"] == body["model"]
                and saved["effective_input"]["sha256"] == digest(raw["prompt_token_ids"])
                and saved["input_sha256"] == digest(msg) and not saved["resampled"]
                and all(sha(path/Path(f).name) == h for f, h in saved["files"].items())
                and records[sid, arm] == dict(id=sid, arm=arm, status=saved["status"],
                                              diagnostics=saved["value"] or [], sha256=sha(path/"result.json"),
                                              failed=saved["status"] == "content_failure"), "Different first check")
    jobs, reused = {}, set()
    for (sid, arm), b in zip(records, release["bindings"], strict=True):
        record = records[sid, arm]
        require((sid, arm, record["sha256"]) == (b["id"], b["arm"], b["result_sha256"]), "Unbound check")
        for k, diag in zip(b["keys"], record["diagnostics"], strict=True):
            msgs = lines.messages(idx[sid], diag)
            require(k == digest([sid, msgs]), "Judge input changed")
            jobs[k] = (sid, msgs)
            if (sid, arm) in {(r["id"],r["arm"]) for r in controls}:
                reused.add(k)
    require(len({k[:10] for k in jobs}) == len(jobs)
            and reused == inputs["codex"].keys() == inputs["machine"].keys(), "Unbound control judgments")
    return records, release, jobs


def corpus(out):
    require(sha(out/"freeze.json") == corrected.COMMON, "Wrong base run")
    inputs, tasks = run.verify(out)
    records, release, jobs = inspect_batch(out, inputs, tasks)
    extra = out.parent/"paper27"
    require(sha(extra/"freeze.json") == REPLACEMENT, "Wrong corrected run")
    change = corrected.verify(extra)
    sid = change["row"]["id"]
    extra_inputs = dict(rows=[change["row"]], controls=[], controls_no_rules=[change["N"]],
                        codex={}, machine={})
    new = [(sid, arm, change["messages"][arm]) for arm in corrected.ORDER]
    fixed, other, more = inspect_batch(extra, extra_inputs, new)
    require(not jobs.keys() & more.keys() and not records.keys() & fixed.keys() and
            len({k[:10] for k in jobs.keys() | more.keys()}) == len(jobs)+len(more), "Overlapping batches")
    for column, value in (("numbers",27), ("rows",change["row"]), ("targets","E1"), ("links",change["links"])):
        inputs[column].insert(26, value)
    require(inputs["numbers"] == list(range(1,34)) and run.totals(inputs) ==
            dict(evaluated_questions=33, evaluated_active_roots=109), "Wrong restored cohort")
    return inputs, {**records, **fixed}, {"common32":release, "paper27":other}, {**jobs, **more}


def packets(out, export=False):
    inputs, records, release, jobs = corpus(out)
    controls = inputs["codex"]
    parts, receipts = [], []
    for j, packet in enumerate(blind.packets(dict(old_codex=controls), jobs), 1):
        path = out.parent/"codex"/str(j)
        keys = {k for p in packet["papers"] for k in p["diagnoses"]}
        if export:
            write(path/"packet.json", packet)
            print(j, len(packet["papers"]), len(keys))
            continue
        require(read(path/"packet.json") == packet, "Blind packet changed")
        answers = study.app.load(path/"decisions.json")
        require(answers.keys() == keys, "Missing decisions")
        parts.append(answers)
        receipts.append(dict(packet=sha(path/"packet.json"), decisions=sha(path/"decisions.json")))
    if export:
        return
    rows = {v["id"]: v for v in inputs["rows"]}
    checked = dict(controls)
    for k, raw in blind.prior.combine(parts, jobs.keys()-controls.keys()).items():
        decision = lines.validate(rows[jobs[k][0]], raw)
        require(decision["location_status"] in ("located", "no_passage"), "Invalid range "+k[:10])
        checked[k] = decision
    sig = digest([sha(Path(__file__)), sha(Path(blind.__file__)), release, receipts, digest(checked)])
    return sig, inputs, records, release, checked, receipts


def coverage(inputs, details):
    """The extra targets are unique roots. Several pointers need not mean several errors."""
    fixed, new, all_roots = set(), set(), set()
    for row, target, spec in zip(inputs["rows"], inputs["targets"], inputs["links"], strict=True):
        prefix = row["id"]+"/"
        fixed.add(prefix+target)
        all_roots.update(prefix+e["root_id"] for e in row["roots"])
        new.update(prefix+root for s in spec for root in s["roots"] if root != target)
    matched = {a: {m["root_id"] for d in ds for m in d["matches"]} for a, ds in details.items()}
    require(len(all_roots) == run.totals(inputs)["evaluated_active_roots"] and len(fixed) == len(inputs["rows"])
            and new <= all_roots
            and all(h <= all_roots for h in matched.values()), "Root ID drift")
    scopes = dict(original=fixed, additional=new, other=all_roots-fixed-new)
    return {k: dict(count=len(g), hits={a: len(h & g) for a,h in matched.items()}) for k,g in scopes.items()}


def joint_grade(inputs, records, judgments, judge):
    """Grade all 132 sheets at once. Only old N is reusable on paper 27."""
    details, counts = {}, {}
    prior = {p["id"]: p[judge] for p in inputs["prior_rows"]}
    for arm in run.ARMS:
        rows, used = [], []
        for row in inputs["rows"]:
            sid = row["id"]
            record = records[sid,arm]
            values = [judgments[digest([sid,lines.messages(row, d)])] for d in record["diagnostics"]]
            adjudicated = lines.original.score_row(row, record, [v["effective_decision"] for v in values],
                                                     [v["span"] for v in values])
            if sid in prior and arm in ("N", "L"):
                require(run.old.parent.summary.paper(adjudicated) == prior[sid][arm], "Original score changed")
            rows.append(adjudicated)
            used.extend(values)
        details[arm] = rows
        counts[arm] = run.base.judge.counts(used)
    report = run.base.assess(dict(protocol=lines.VERSION, first_pass=counts, coverage=run.totals(inputs),
                                  recorded_tasks={a: len(rows) for a,rows in details.items()},
                                  provisional_scores={a: run.direct.step_match.summarize(rows)
                                                      for a,rows in details.items()}))
    if report["formal_metrics_released"]:
        report["panels"] = run.panels(details, inputs)
        require(report["panels"]["all"]["scores"] == report["scores"], "Denominator drift")
    return details, report


def score(out, launch):
    sig, inputs, records, release, checked, receipts = packets(out)
    folder = "attempts/"+str(launch)
    first = read(out/"readout.json")
    deployment = read(out/folder/"deployment.json")
    cfg = run.base.judge.contract()
    require(read(out/folder/"exit.json")["code"] == 0 and read(out/folder/"disconnect_acceptance.json")["passed"]
            and read(out/folder/"replay.json") == dict(freeze=sha(out/"freeze.json"), result=sha(out/"readout.json"))
            and deployment["configuration_sha256"] == sha(out/"freeze.json")
            and deployment["model"] == cfg["model"] and deployment["fixed_date"] == cfg["fixed_harmony_date"]
            and not read(out/folder/"release.json")["owned_gpu_pids"], "Incomplete deployment")
    extra = out.parent/"paper27"
    addition = read(extra/"readout.json")
    require(read(extra/folder/"exit.json")["code"] == 0 and read(extra/folder/"disconnect_acceptance.json")["passed"]
            and read(extra/folder/"service.json") == dict(deployment=sha(out/folder/"deployment.json"),
                                                          parent=corrected.COMMON)
            and read(extra/folder/"replay.json") == dict(freeze=REPLACEMENT, result=sha(extra/"readout.json")),
            "Incomplete correction")
    orig = read(out/"scoring/decisions.json")
    amended = read(extra/"scoring/decisions.json")
    values = {**orig, **amended}
    primary, report = joint_grade(inputs, records, checked, "codex")
    secondary, machine = joint_grade(inputs, records, values, "machine")
    scored = {a: data[:26]+data[27:] for a,data in secondary.items()}
    require(report["formal_metrics_released"] and values.keys() == checked.keys()
            and all(values[k] == v for k,v in inputs["machine"].items())
            and scored == read(out/"scoring/details.json") and first["details"] == digest(scored)
            and first["decisions"] == digest(orig) and first["publication"] == digest(release["common32"])
            and addition == dict(freeze=REPLACEMENT, decisions=digest(amended), new=len(amended),
                                 publication=digest(release["paper27"])), "Judge or denominator drift")
    machine.update(new=len(checked)-len(inputs["codex"]), reused=len(inputs["machine"]),
                   details=digest(secondary), decisions=digest(values), publication=digest(release))
    for arm in run.ARMS:
        for x,y in zip(primary[arm], secondary[arm], strict=True):
            require(all(x[k] == y[k] for k in ("id","gt","failed","published")), "Different outputs")
    ok = machine["formal_metrics_released"]
    paper = run.old.parent.summary.paper
    papers = []
    for i, (row,target,spec) in enumerate(zip(inputs["rows"], inputs["targets"], inputs["links"], strict=True)):
        papers.append(dict(i=inputs["numbers"][i], id=row["id"], original=target, locations=len(spec),
                           linked=sum(len(s["ids"]) for s in spec),
                           targets=sorted({r for s in spec for r in s["roots"]}),
                           codex={a: paper(primary[a][i]) for a in run.ARMS},
                           machine={a: paper(secondary[a][i]) for a in run.ARMS} if ok else None))
    files = ["freeze.json", "inputs.json", "published_checks.json", "scoring/publication.json", "readout.json",
             "scoring/details.json", "scoring/decisions.json",
             *[folder+"/"+f+".json" for f in ("disconnect_acceptance", "deployment", "exit", "replay", "release")]]
    evidence = {str((out/f).relative_to(out.parent)):sha(out/f) for f in files}
    for f in ("freeze.json","inputs.json","published_checks.json","scoring/publication.json",
              "scoring/decisions.json","readout.json",
              *[folder+"/"+k+".json" for k in ("disconnect_acceptance","exit","service","replay")]):
        evidence["paper27/"+f] = sha(extra/f)
    result = dict(experiment=study.NAME, date="2026-12-15", checker="GPT-OSS-120B medium",
                  parent=run.old.NAME, parent_sha256=study.SOURCE, developer_panel=True,
                  arms=dict(N="单位置", L="单位置加规则", U="多位置", V="多位置加规则"),
                  design="同一组题和学生原答，每组每卷一次完整首检。V 沿用 L 的所有规则，仅用编号关联通过核查的位置。U 与 V 同提示、同原句和出现序号。已知错因参与位置核实。",
                  metric="以全部发布计整卷 F1，按题族配对。主比较 V−U，V−L 和 U−N 衡量增加位置后的变化。",
                  paired_families=len(papers), roots=run.totals(inputs)["evaluated_active_roots"],
                  correction=dict(paper=27, omitted=corrected.OMIT, linked_instead=corrected.RESTORE,
                                  reused=["N"], rerun=["L"], new=["U","V"]),
                  new_checks=len(papers)*2+1, reused_checks=len(papers)*2-1,
                  locations=sum(p["locations"] for p in papers), linked=sum(p["linked"] for p in papers),
                  new_judgments=machine["new"], reused_judgments=machine["reused"],
                  primary_judge="Codex", supplemental_judge="120B", human_gold=False,
                  primary=dict(**report["panels"], targets=coverage(inputs, primary)),
                  supplemental=dict(**machine["panels"], targets=coverage(inputs, secondary)) if ok else None,
                  rows=papers, codex=sig, sha256=evidence)
    report.update(configuration=sig, receipts=receipts, judgments=digest(checked), details=digest(primary))
    return primary, report, secondary, machine, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export","validate","codex","confirm","replay"])
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--launch", type=int, default=1)
    parser.add_argument("--stage", choices=["codex"])
    args = parser.parse_args()
    if args.action == "export":
        return packets(study.RUN, export=True)
    if args.action == "validate":
        print(packets(study.RUN)[0])
        return
    if args.action == "replay":
        folder = study.ROOT/"codex"
        attempt = folder/"attempts"/str(args.attempt)
        receipt = read(attempt/"receipt.json")
        inputs, _ = run.verify(study.RUN)
        require(study.reviewed() == (inputs["links"], inputs["receipts"]), "Review record drift")
        require(corrected.material() == corrected.verify(corrected.ROOT), "Correction drift")
        for name, result in zip(FILES, score(study.RUN, args.launch), strict=True):
            path = folder/(name+".json")
            require(read(path) == result and sha(path) == receipt[name], "Replay mismatch")
        require(read(attempt/"exit.json")["code"] == 0 and read(attempt/"disconnect_acceptance.json")["passed"]
                and receipt["configuration"] == read(folder/"results.json")["codex"], "Incomplete CPU receipt")
        print(sha(folder/"results.json"))
        return
    out, _, check = run.host()
    folder = out.parent/"codex"
    signature = packets(out)[0]

    def publish(attempt):
        results = score(out, args.launch)
        require(packets(out)[0] == signature, "Changed before publication")
        receipt = {}
        for name, result in zip(FILES, results, strict=True):
            path = folder/(name+".json")
            write(path, result)
            receipt[name] = sha(path)
        write(attempt/"receipt.json", dict(configuration=signature, **receipt))

    run.runner.detached(folder, args.attempt, signature, publish, args.action == "confirm", check_host=check)


if __name__ == "__main__":
    main()
