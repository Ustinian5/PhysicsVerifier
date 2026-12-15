"""Blind, score and replay the matched no-rule arm of the December 15 location study."""
import argparse
from pathlib import Path

from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import digest, read, sha
from scripts import ablate_application33 as run

blind, require, write = run.parent.blind, run.require, run.write
FREEZE = "12127f251bf48bdfda49b3e0aada231a93f3fb67bbeb2bada0f16d4fe6addd7c"
FILES = ("details", "readout", "results")


def corpus(out):
    require(sha(out/"freeze.json") == FREEZE, "Unknown freeze")
    inputs, tasks = run.verify(out)
    new = read(out/"published_checks.json")
    release = read(out/"scoring/publication.json")
    source = dict(arms=list(run.ARMS), freeze=FREEZE, published=sha(out/"published_checks.json"),
                  parent=run.SOURCE)
    require(release["protocol_sha256"] == run.direct.JUDGE and release["source"] == source
            and release["coverage"] == dict(evaluated_questions=33, evaluated_active_roots=109),
            "Different publication or grading contract")
    jobs, bindings, reused = {}, [], set()
    for (sid, msg), row, item, ctrl, req in zip(tasks, inputs["rows"], new, inputs["controls"],
                                               inputs["parent_requests"], strict=True):
        path = out/"checks/N"/sid
        value, raw = read(path/"result.json"), read(path/"raw.json")
        require(read(path/"request.json")["request"] == dict(req, messages=msg)
                and raw["model"] == req["model"] and not value["resampled"]
                and value["input_sha256"] == digest(msg)
                and value["effective_input"]["sha256"] == digest(raw["prompt_token_ids"])
                and all(sha(path/Path(f).name) == h for f, h in value["files"].items())
                and item == dict(id=sid, arm="N", status=value["status"], diagnostics=value["value"] or [],
                                 failed=value["status"] == "content_failure", sha256=sha(path/"result.json")),
                "First check or model receipt changed")
        for record in (item, ctrl):
            keys = []
            for diag in record["diagnostics"]:
                messages = lines.messages(row, diag)
                key = digest([sid, messages])
                jobs[key] = (sid, messages)
                keys.append(key)
            if record["arm"] == "L":
                reused.update(keys)
            bindings.append(dict(id=sid, arm=record["arm"], result_sha256=record["sha256"], keys=keys))
    require(bindings == release["bindings"] and len({k[:10] for k in jobs}) == len(jobs)
            and reused == inputs["codex"].keys() == inputs["machine"].keys(), "Unbound judge input")
    return inputs, new, release, jobs


def packets(out, export=False):
    inputs, new, release, jobs = corpus(out)
    controls = inputs["codex"]
    parts, receipts = [], []
    for j, packet in enumerate(blind.packets(dict(old_codex=controls), jobs), 1):
        path = out/"codex"/str(j)
        keys = {k for p in packet["papers"] for k in p["diagnoses"]}
        if export:
            write(path/"packet.json", packet)
            print(j, len(packet["papers"]), len(keys))
            continue
        require(read(path/"packet.json") == packet, "Unbound packet")
        part = run.experiment.app.load(path/"decisions.json")
        require(keys == part.keys(), "Incomplete reviews")
        parts.append(part)
        receipts.append(dict(packet=sha(path/"packet.json"), decisions=sha(path/"decisions.json")))
    if export:
        return
    checked = dict(controls)
    rows = {r["id"]: r for r in inputs["rows"]}
    for k, raw in blind.prior.combine(parts, jobs.keys()-controls.keys()).items():
        item = lines.validate(rows[jobs[k][0]], raw)
        require(item["location_status"] in ("located", "no_passage"), "Invalid line range "+k[:10])
        checked[k] = item
    signature = digest([FREEZE, sha(Path(__file__)), sha(Path(blind.__file__)), release, receipts, digest(checked)])
    return signature, inputs, new, release, checked, receipts


def summarize(panel, inputs):
    if not panel["formal_metrics_released"]:
        return None
    target = {r["id"]+"/"+t for r, t in zip(inputs["rows"], inputs["targets"], strict=True)}
    result = {k: panel[k] for k in ("scores", "all_published", "locatable", "gained", "lost", "target_hits")}
    for group, on_target in (("designated", True), ("other", False)):
        hits = {a: len(result["target_hits"][a]) for a in run.ARMS}
        if not on_target:
            hits = {a: result["scores"][a]["hits"]-hits[a] for a in run.ARMS}
        changes = {k: sum((r in target) == on_target for r in result[k]) for k in ("gained", "lost")}
        require(hits["L"]-hits["N"] == changes["gained"]-changes["lost"], "Root accounting drift")
        result[group] = dict(hits=hits, **changes)
    return result


def score(out, launch):
    sig, inputs, new, release, checked, receipts = packets(out)
    folder = f"attempts/{launch}"
    machine = read(out/"readout.json")
    require(read(out/folder/"exit.json")["code"] == 0 and read(out/folder/"disconnect_acceptance.json")["passed"]
            and read(out/folder/"replay.json") == dict(freeze=FREEZE, result=sha(out/"readout.json"))
            and read(out/folder/"deployment.json")["configuration_sha256"] == FREEZE
            and not read(out/folder/"release.json")["owned_gpu_pids"], "Incomplete machine run")
    decisions = read(out/"scoring/decisions.json")
    primary, report = run.paired(inputs, new, checked, "codex")
    secondary, rebuilt = run.paired(inputs, new, decisions, "machine")
    require(report["formal_metrics_released"] and decisions.keys() == checked.keys()
            and all(decisions[k] == v for k, v in inputs["machine"].items())
            and read(out/"scoring/details.json") == secondary
            and machine == dict(rebuilt, new=len(checked)-len(inputs["codex"]), reused=len(inputs["machine"]),
                                publication=digest(release), decisions=digest(decisions), details=digest(secondary)),
            "Different grades, reuse or coverage")
    for arm in run.ARMS:
        for a, b in zip(primary[arm], secondary[arm], strict=True):
            require(all(a[k] == b[k] for k in ("id", "published", "gt", "failed")), "Denominator drift")
    papers = []
    for i, (row, target) in enumerate(zip(inputs["rows"], inputs["targets"], strict=True)):
        papers.append(dict(i=i+1, id=row["id"], target=target,
                           codex={a: run.parent.summary.paper(primary[a][i]) for a in run.ARMS},
                           machine={a: run.parent.summary.paper(secondary[a][i]) for a in run.ARMS}
                           if machine["formal_metrics_released"] else None))
    files = ["freeze.json", "inputs.json", "published_checks.json", "scoring/publication.json", "readout.json",
             "scoring/details.json", "scoring/decisions.json",
             *[folder+"/"+f+".json" for f in ("disconnect_acceptance", "deployment", "exit", "replay", "release")]]
    results = dict(experiment=run.NAME, date="2026-12-15", checker="GPT-OSS-120B medium",
                   parent=run.experiment.app.NAME, parent_sha256=run.SOURCE, developer_panel=True,
                   arms=dict(N="新提示和准确位置", L="同一提示和位置，加原专家规则及对应编号"),
                   design="从 L 实际请求删去 Reference material 和 Designated step.rule。原句、出现序号、提示和模型参数不变。每卷每组一次首检。已知标注参与选点，不检验自动定位。",
                   metric="整卷全部发布，L 减 N。按题族配对。每卷一个指定目标，另有 76 个其他根因。",
                   paired_families=len(papers), roots=sum(p["gt"] for p in primary["N"]),
                   new_checks=len(new), reused_checks=len(inputs["controls"]),
                   new_judgments=machine["new"], reused_judgments=machine["reused"],
                   primary_judge="Codex", supplemental_judge="120B", human_gold=False,
                   primary=summarize(report, inputs), supplemental=summarize(machine, inputs),
                   rows=papers, codex=sig, sha256={f: sha(out/f) for f in files})
    report.update(configuration=sig, receipts=receipts, judgments=digest(checked), details=digest(primary))
    return primary, report, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "validate", "codex", "confirm", "replay"])
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--launch", type=int, default=1)
    parser.add_argument("--stage", choices=["codex"])
    args = parser.parse_args()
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
            require(read(path) == result and sha(path) == receipt[name], "Replay mismatch")
        require(read(attempt/"exit.json")["code"] == 0 and read(attempt/"disconnect_acceptance.json")["passed"]
                and receipt["configuration"] == read(folder/"results.json")["codex"], "Missing CPU receipt")
        print(sha(folder/"results.json"))
        return
    out, _, check = run.host()
    folder = out/"codex"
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
