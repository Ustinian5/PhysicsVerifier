"""Blind review and offline CPU scoring of the task-specific 33-paper intervention."""
import argparse
from pathlib import Path

from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import digest, read, sha
from scripts import audit_guidance33 as blind, report_guidance33 as summary, run_application33 as run

app, prior, require, write = run.app, run.prior, run.require, run.write
FREEZE = "eee9647cdc33bd4d6158322d836a56b6b6a1f2bbbc1a2765f32f1b6ac6462602"


def materials(out):
    """Report the exact selected inputs separately from the two private review roles."""
    require(sha(out/"freeze.json") == FREEZE, "Wrong application freeze")
    inputs, _, _ = run.verify(out)
    require(all(sha(out/f) == h for f, h in inputs["sources"].items()), "Changed review record")
    cards = []
    for i, entry in enumerate(inputs["guides"]):
        part, key = str(i % 3 + 1), str(i+1)
        spec = entry["spec"]
        sub = out / "v1" / part
        chosen = read(out/"author"/part/"decisions.json")[key]
        updated = out/"v2"/part/"amendments.json"
        if updated.exists() and key in read(updated):
            chosen = read(updated)[key]
            sub = updated.parent
        probe = read(sub/"probe/decisions.json")[key]
        match = read(sub/"match/decisions.json")[key]
        require(chosen == dict(spec, why=chosen["why"]) and entry["root"] == match["root"],
                "Review is for a different guide")
        cards.append(dict(paper=i+1, id=entry["id"], revision=sub.parent.name,
                          location={k: spec[k] for k in ("rule", "quote", "occurrence")},
                          procedure=spec["action"], hidden=dict(probe=probe, match=match)))
    return dict(freeze=FREEZE, prompt=app.PROMPT, cards=cards,
                scope="开发集已知错因配对。L 和 G 收到 location，只有 G 收到 procedure。hidden 仅供离线复核，任何检查请求均不含这部分。")


def corpus(out):
    require(sha(out/"freeze.json") == FREEZE, "Wrong launch")
    inputs, tasks, stamp = run.verify(out)
    original = inputs["original"]
    rows = {r["id"]: r for r in original["data"]["rows"]}
    publication = read(out/"published_checks.json")
    records = {(p["id"], p["arm"]): p for p in publication}
    release = read(out/"scoring/publication.json")
    order = [(sid, arm) for sid in rows for arm in prior.ARMS]
    require(list(records) == order == [(b["id"], b["arm"]) for b in release["bindings"]]
            and len(publication) == len(order) and release["protocol_sha256"] == run.direct.JUDGE
            and release["source"]["checks_sha256"] == sha(out/"published_checks.json")
            and release["source"]["freeze_sha256"] == FREEZE, "Wrong publications")
    for old in original["publication"]:
        arm = {"pure": "P", "treeexpert": "R"}[old["arm"]]
        require(records[old["id"], arm] == dict(old, arm=arm), "Changed control")
    for sid, arm, messages in tasks:
        path = out/"checks"/arm/sid
        value = read(path/"result.json")
        request = read(path/"request.json")["request"]
        raw = read(path/"raw.json")
        item = records[sid, arm]
        require(request == run.prep.body(messages, run.base.judge.contract()["model"])
                and raw["model"] == request["model"]
                and value["effective_input"]["sha256"] == digest(raw["prompt_token_ids"])
                and value["input_sha256"] == digest(messages) and not value["resampled"]
                and all(sha(path/Path(f).name) == h for f, h in value["files"].items())
                and sha(path/"result.json") == item["sha256"]
                and (value["value"] or []) == item["diagnostics"] and value["status"] == item["status"]
                and item["failed"] == (value["status"] == "content_failure"), "Unverified first check")
    jobs = {}
    for binding in release["bindings"]:
        sid = binding["id"]
        rec = records[sid, binding["arm"]]
        require(rec["sha256"] == binding["result_sha256"], "Different publication receipt")
        for key, diag in zip(binding["keys"], rec["diagnostics"], strict=True):
            msgs = lines.messages(rows[sid], diag)
            require(key == digest([sid, msgs]), "Changed judge input")
            jobs[key] = (sid, msgs)
    require(original["old_codex"].keys() <= jobs.keys()
            and len({k[:10] for k in jobs}) == len(jobs), "Unbound or ambiguous judge key")
    return inputs, records, release, jobs


def packets(out, export=False):
    inputs, records, release, jobs = corpus(out)
    original = inputs["original"]
    parts, receipts = [], []
    for j, packet in enumerate(blind.packets(original, jobs), 1):
        folder = out/"codex"/str(j)
        keys = {k for p in packet["papers"] for k in p["diagnoses"]}
        if export:
            write(folder/"packet.json", packet)
            print(j, len(packet["papers"]), len(keys))
            continue
        require(read(folder/"packet.json") == packet, "Unbound packet")
        part = app.load(folder/"decisions.json")
        require(set(part) == keys, "Inconsistent reviews")
        parts.append(part)
        receipts.append(dict(packet=sha(folder/"packet.json"), decisions=sha(folder/"decisions.json")))
    if export:
        return
    new = jobs.keys() - original["old_codex"].keys()
    decisions = {**original["old_codex"], **blind.prior.combine(parts, new)}
    by_id = {r["id"]: r for r in original["data"]["rows"]}
    checked = {}
    for k, value in decisions.items():
        item = lines.validate(by_id[jobs[k][0]], value)
        require(item["location_status"] in ("located", "no_passage"), "Invalid reference " + k[:10])
        checked[k] = item
    signature = digest([FREEZE, sha(Path(__file__)), sha(Path(blind.__file__)), sha(Path(summary.__file__)),
                        release, receipts, digest(decisions)])
    return signature, inputs, records, release, checked, receipts


def target_hits(details, guides):
    hits = {}
    for arm, group in details.items():
        found = []
        for i, (row, g) in enumerate(zip(group, guides, strict=True), 1):
            require(row["id"] == g["id"], "Target order changed")
            if g["root"] in summary.paper(row)["hits"]:
                found.append(i)
        hits[arm] = found
    return hits


def score(out, attempt=1):
    sig, inputs, records, release, checked, receipts = packets(out)
    original = inputs["original"]
    data = original["data"]
    controls = data["direct"]
    folder = f"attempts/{attempt}"
    machine = read(out/"readout.json")
    require(read(out/folder/"exit.json")["code"] == 0 and read(out/folder/"disconnect_acceptance.json")["passed"]
            and read(out/folder/"replay.json") == dict(freeze=FREEZE, result=sha(out/"readout.json"))
            and machine["freeze"] == FREEZE and machine["publication"] == digest(release), "Unfinished launch")
    primary, counts = prior.score(original, records, release, checked)
    decisions = read(out/"scoring/decisions.json")
    secondary, machine_counts = prior.score(original, records, release, decisions)
    require(secondary == read(out/"scoring/details.json") and machine["details"] == digest(secondary)
            and machine["decisions"] == digest(decisions) and set(checked) == set(decisions)
            and all(machine["first_pass"][a]["total"] == v["total"] for a, v in machine_counts.items()),
            "Different blinded judgments")
    for a in prior.ARMS:
        for left, right in zip(primary[a], secondary[a], strict=True):
            require(all(left[f] == right[f] for f in ("published", "gt", "failed", "id")), "Denominator drift")
    primary_panels = prior.study.comparisons(primary, controls)
    codex = dict(primary="Codex", configuration=sig, receipts=receipts, counts=counts,
                 judgments=digest(checked), details=digest(primary), panels=primary_panels)
    machine_ok = machine["formal_metrics_released"]
    papers = []
    for i, g in enumerate(inputs["guides"]):
        papers.append(dict(i=i+1, id=g["id"], target=g["root"], rule=g["spec"]["rule"], spec=digest(g["spec"]),
                           codex={a: summary.paper(primary[a][i]) for a in prior.ARMS},
                           machine={a: summary.paper(secondary[a][i]) for a in prior.ARMS} if machine_ok else None))
    audit_files = ["freeze.json", "inputs.json", "published_checks.json", "scoring/publication.json",
                   "readout.json", "scoring/decisions.json", "scoring/details.json",
                   *[folder+"/"+f+".json" for f in ("disconnect_acceptance", "exit", "replay")]]
    for name in ("deployment", "release"):
        path = folder+"/"+name+".json"
        if (out/path).exists():
            audit_files.append(path)
    report = dict(experiment=app.NAME, date="2026-12-15", checker="GPT-OSS-120B medium",
                  parent=run.direct.NAME, parent_sha256=original["source"], developer_panel=True,
                  design="已知错因对齐的开发集。每组每卷一次整卷首检。新两组的提示、原规则、原句和规则编号一致，G 增加本题的重算方法。旧版 L、G 不计入。",
                  arms=dict(P="纯首检", R="原规则", L="新提示和指定原句", G="新提示、指定原句和重算方法"),
                  metric="全部发布。G−P 为主比较，G−L 衡量同一位置额外给方法。按题族配对。",
                  paired_families=len(papers), roots=sum(r["gt"] for r in primary["P"]),
                  new_checks=2*len(papers), reused_checks=len(original["publication"]),
                  new_judgments=machine["new"], reused_judgments=machine["reused"],
                  failed=[dict(i=p["i"], arm=a) for p in papers for a in prior.ARMS if p["codex"][a]["failed"]],
                  primary_judge="Codex", supplemental_judge="120B", human_gold=False,
                  primary=summary.comparison(primary, controls, primary_panels),
                  supplemental=summary.comparison(secondary, controls, machine["panels"]) if machine_ok else None,
                  targets=dict(codex=target_hits(primary, inputs["guides"]),
                               machine=target_hits(secondary, inputs["guides"]) if machine_ok else None),
                  rows=papers, codex=sig, sha256={f: sha(out/f) for f in audit_files})
    return primary, codex, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["materials", "export", "validate", "codex", "confirm", "replay"])
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--launch", type=int, default=1)
    parser.add_argument("--stage", choices=["codex"])
    args = parser.parse_args()
    if args.action == "materials":
        write(Path("experiments/expert_application33_guides.json"), materials(app.ROOT))
        return
    if args.action == "export":
        return packets(app.ROOT, export=True)
    if args.action == "validate":
        print(packets(app.ROOT)[0])
        return
    if args.action == "replay":
        folder = app.ROOT/"codex"
        replayed = score(app.ROOT, args.launch)
        for name, result in zip(["details", "readout", "results"], replayed, strict=True):
            require(read(folder/(name+".json")) == result, "Replay mismatch")
        require(read(folder/f"attempts/{args.attempt}/exit.json")["code"] == 0 and
                read(folder/f"attempts/{args.attempt}/receipt.json")["results"] == sha(folder/"results.json"),
                "Incomplete CPU scoring")
        print(sha(folder/"results.json"))
        return
    out, _, check = run.host()
    folder = out/"codex"
    signature = packets(out)[0]

    def publish(attempt):
        results = score(out, args.launch)
        require(packets(out)[0] == signature, "Changed before publication")
        receipt = {}
        for name, result in zip(["details", "readout", "results"], results, strict=True):
            path = folder/(name+".json")
            write(path, result)
            receipt[name] = sha(path)
        write(attempt/"receipt.json", dict(configuration=signature, **receipt))

    run.runner.detached(folder, args.attempt, signature, publish, args.action == "confirm", check_host=check)


if __name__ == "__main__":
    main()
