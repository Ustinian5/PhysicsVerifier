"""Freeze expert tree assignments, check once with STEP_DIRECT and blind-score the fixed 33.

Run prepare offline from the project root. Copy only inputs.json and freeze.json
to the named personal results directory, then use verify / run / confirm there.
The existing detached launcher owns the GPU and replays all receipts on exit.
"""
import argparse
import json
import socket
from pathlib import Path

from rule_framework import step_match, verifier_english as english
from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import fixed_step_direct as fixed
from scripts.score_step_exam_reference import paired_f1

runner = fixed.runner
base, require, write = runner.base, runner.require, runner.write
NAME = "expert_direct33_20261214"
ROOT = Path("results/qwen30b_step_verifier")
BENCH = ROOT / "english_blind_verifier"
PAPER = BENCH / "skill_transfer_study_20261205/append-v1/bundle.json"
BANK = Path("results") / NAME / "bank.json"
REVIEW = Path("experiments/expert_direct33_review.json")
ARMS = ("pure", "treeexpert")
FIELD = "Reference material"
JUDGE = "3b21448d930955b1de69b4ec0eff49c0ea9247304a455a1fe2051ea29b8dc43f"


def material(rule):
    title, text = rule["text"].split("\n", 1)
    return dict(id="exp_" + digest(rule["id"])[:16], title=title, text=text)


def messages(row, items):
    """Keep the original two messages byte-for-byte except the appended field."""
    prompt = english.direct_messages(row, english.STEP_DIRECT)
    if items:
        require(len(items) <= 6 and len({v["id"] for v in items}) == len(items)
                and len({(v["title"], v["text"]) for v in items}) == len(items)
                and all(set(v) == {"id", "title", "text"} and all(v.values()) for v in items),
                "Incomplete, duplicate or oversized material")
        # The receipt writer sorts keys. Keep the wire order stable after reload.
        items = [{k: v[k] for k in ("id", "title", "text")} for v in items]
        suffix = json.dumps(items, ensure_ascii=False).replace("<|", "\\u003c|")
        content = prompt[1]["content"]
        prompt[1]["content"] = content[:-1] + ', "Reference material": ' + suffix + "}"
        require(json.loads(prompt[1]["content"]) == {**json.loads(content), FIELD: items},
                "Unexpected rule delivery")
    base.checker.assert_no_control_tokens(prompt)
    return prompt


def isolation(rows, rules):
    files = dict(components=ROOT / "corrected/source_screen/family_components.json",
                 split=ROOT / "corrected/source_screen/split.json",
                 hipho=ROOT / "hipho_overlap_audit.json",
                 sources=BENCH / "full_reference_units/construction/inputs.json",
                 crosswalk=Path("results/solver_fixed33_1208/audit.json"))
    units = read(files["components"])["components"]
    component = {sid: c["id"] for c in units for sid in c["members"]}
    mapping = read(files["crosswalk"])["rows"]
    require([a["original_id"] for a in mapping] == [r["id"] for r in rows]
            and all(not a["isolation_hits"] for a in mapping), "Changed panel")
    families = [component.get(x["source"], x["source"]) for x in mapping]
    sources = {r["sources"][0] for r in rules}
    require(len(set(families)) == 33 and len(sources) > 96
            and sources <= {r["id"] for r in read(files["split"])["build"]}
            and not {component[k] for k in sources}.intersection(families), "Family overlap")
    history = {x["id"]: x for x in read(files["sources"]) if x["id"] in sources}
    for rule in rules:
        sid, = rule["sources"]
        ref = history[sid]["official_reference"]
        require(ref["label"] and ref["marking"] and rule["official"] == {
            english.EXAM_REFERENCE: digest(ref["label"]),
            "Marking criteria from the construction problem source": digest(ref["marking"])},
            "Incomplete official source " + sid)
    held = read(files["hipho"])
    require(held["benchmark_rows"] == len(held["question_references"]) == 128
            and held["benchmark_sha256"] == "6ca95621b3b37490fbf4d4092d82e0d4dd471b4d6c9fe6f3bf3b957f7e802a59",
            "Changed HiPhO exclusion")
    guard = base.FamilyScreen(held["question_references"] + rows)
    for x in [*history.values(), *[dict(id=z["id"], question=z["text"]) for z in rules]]:
        require(not guard.matches(x), "Source/derived material overlap " + x["id"])
    reverse = base.FamilyScreen(held["question_references"] + list(history.values()))
    for x in rows:
        require(not reverse.matches(x) and all(m["heldout_id"] == x["id"] for m in guard.matches(x)),
                "Overlapping target " + x["id"])
    return dict(families=families, sources=sorted(sources), files={str(f): sha(f) for f in files.values()})


def assignments(rows, rules, review):
    require(review["bank"] == sha(BANK) and review["bundle"] == sha(PAPER)
            and len(rules) == len({r["id"] for r in rules}) == review["candidates"],
            "Different rule bank or panel")
    entries = review["rows"]
    require([z["i"] for z in entries] == list(range(1, 34)), "Incomplete review")
    deliveries = []
    for row, entry in zip(rows, entries, strict=True):
        require(row["id"] == entry["id"], "Out-of-order paper")
        active = {v["root_id"] for v in row["roots"]}
        require(active == {x["error_id"].split("/")[-1] for x in row["gt"]}, "Bad root binding")
        items = []
        for choice in entry["selected"]:
            n = choice["n"]
            require(1 <= n <= len(rules) and rules[n-1]["id"] == choice["candidate"]
                    and choice["grade"] in ("D", "L") and choice["reason"]
                    and set(choice["roots"]) and set(choice["roots"]) <= active,
                    "Unaudited candidate")
            items.append(material(rules[n-1]))
        require(3 <= len(items) <= 6, "Expected 3 to 6 checked rules per paper")
        deliveries.append(items)
    return deliveries


def tasks(rows, deliveries):
    for index, (row, items) in enumerate(zip(rows, deliveries, strict=True)):
        require(3 <= len(items) <= 6, "Outside the matched material range")
        for arm in (ARMS if index % 2 == 0 else ARMS[::-1]):
            yield row["id"], arm, messages(row, items if arm != "pure" else [])


def signature(data):
    rows, deliveries = data["rows"], data["deliveries"]
    require(len({r["id"] for r in rows}) == len(rows) == len(deliveries) == 33
            and sum(len(r["gt"]) for r in rows) == 109, "Different cohort")
    require(digest(base.judge.contract()) == JUDGE, "Line judge code or contract changed")
    return dict(benchmark=digest(rows), deliveries=digest(deliveries), judge=JUDGE,
                code=sha(Path(__file__)), prompt=digest(english.STEP_DIRECT),
                requests=[[sid, arm, digest(m)] for sid, arm, m in tasks(rows, deliveries)])


def prepare(out):
    from scripts.expand_expert_direct33 import expand

    old = read("experiments/expert_rule_fit_33.json")
    require(all(sha(Path(k)) == v for k, v in old["source_sha256"].items()), "History drift")
    plan = BENCH / "step_pure/plan.json"
    config = read(plan)["configuration"]
    judge = base.judge.contract()
    require(sha(plan) == fixed.PLAN and sha(BENCH / "step_judge_lines/protocol.json") == fixed.JUDGE
            and config["pure_prompt"] == english.STEP_DIRECT and config["arms"] == ["pure"]
            and config["model"]["model"] == judge["model"] and config["fixed_harmony_date"] == judge["fixed_harmony_date"]
            and config["limits"]["max_tokens_per_response"] == 16384, "Unexpected baseline")
    rows = [p["row"] for p in read(PAPER)]
    bank = expand()
    require(bank == read(BANK) and bank["new_reviews"] > 0, "Expanded authoring records changed")
    rules = bank["treeexpert"]
    proof = isolation(rows, rules)
    review = read(REVIEW)
    data = dict(rows=rows, deliveries=assignments(rows, rules, review),
                direct=[any(c["grade"] == "D" for c in r["selected"]) for r in review["rows"]])
    stamp = dict(**signature(data), isolation=proof, bank=sha(BANK), review=sha(REVIEW),
                 original_plan=fixed.PLAN, bundle=sha(PAPER), inputs=digest(data))
    write(out / "inputs.json", data)
    write(out / "freeze.json", stamp)
    verify(out)
    return stamp


def verify(out):
    data, stamp = read(out / "inputs.json"), read(out / "freeze.json")
    require(digest(data) == stamp["inputs"] and stamp["original_plan"] == fixed.PLAN
            and all(stamp[k] == v for k, v in signature(data).items()), "Changed frozen experiment")
    return data, stamp


def score_panel(details, indices):
    if not indices:
        return None
    pairs = [[details[arm][i] for i in indices] for arm in ARMS]
    published = [[dict(row, locatable=row["published"]) for row in part] for part in pairs]
    hits = [{m["root_id"] for row in group for m in row["matches"]} for group in pairs]
    return dict(scores={k: step_match.summarize(v) for k, v in zip(ARMS, pairs)},
                all_published=paired_f1(*published), locatable=paired_f1(*pairs),
                gained=sorted(hits[1] - hits[0]), lost=sorted(hits[0] - hits[1]))


def summary(details, direct):
    return dict(all=score_panel(details, range(len(direct))),
                with_direct=score_panel(details, [i for i, v in enumerate(direct) if v]),
                partial_only=score_panel(details, [i for i, v in enumerate(direct) if not v]))


def validate(value):
    base.checker.validate_diagnostics(value)
    for item in value["diagnostics"]:
        refs = item.get("reference_ids", [])
        require(isinstance(refs, list) and all(isinstance(x, str) for x in refs), "Invalid reference IDs")
    return value["diagnostics"]


def measure(out, endpoint, tokenizer=None, client=None):
    data, stamp = verify(out)
    rows, deliveries = data["rows"], data["deliveries"]
    judge = base.judge.contract()
    require(endpoint in ("http://127.0.0.1:18253/v1", "http://127.0.0.1:18083/v1"), "Wrong service")
    config = dict(model=judge["model"], fixed_harmony_date=judge["fixed_harmony_date"],
                  limits=judge["limits"], api_base=endpoint, online_reference_visible=False,
                  freeze=sha(out / "freeze.json"))
    plan = dict(configuration=config, configuration_sha256=digest(config))
    timeout = config["limits"]["request_timeout_seconds"]
    publication = {}
    for i, (sid, arm, prompt) in enumerate(tasks(rows, deliveries), 1):
        folder = out / "checks" / arm / sid
        require(not (out / "STOP").exists(), "Stop requested")
        require(client is not None or (folder / "result.json").is_file(), "Missing check for replay")
        saved = base.transport.request_once(out, folder, prompt, 16384, validate, plan,
                                            tokenizer, client, available=timeout)
        body = read(folder / "request.json")["request"]
        require(body == dict(model=config["model"], messages=prompt, max_tokens=16384, temperature=0,
                             top_p=1, stream=False, return_token_ids=True, reasoning_effort="medium"),
                "Request changed")
        failed = saved["status"] == "content_failure"
        publication[sid, arm] = dict(status=saved["status"], failed=failed,
                                     diagnostics=[] if failed else saved["value"],
                                     sha256=sha(folder / "result.json"))
        if client is not None:
            atomic(out / "progress.json", dict(completed=i, total=len(stamp["requests"])))
    write(out / "published_checks.json", [dict(id=sid, arm=arm, **d)
                                          for (sid, arm), d in publication.items()])
    coverage = dict(evaluated_questions=len(rows), evaluated_active_roots=sum(len(r["gt"]) for r in rows))
    source = dict(arms=list(ARMS), freeze_sha256=config["freeze"],
                  checks_sha256=sha(out / "published_checks.json"))
    scoring = out / "scoring"
    first = base.judge.evaluate(scoring, (rows, publication, coverage, source), out / "blind_judge",
                                endpoint=endpoint, tokenizer=tokenizer, client=client)
    report = base.assess(first)
    report.update(checks=len(stamp["requests"]), unique_judgments=first["unique"]["total"],
                  n_rules=[len(items) for items in deliveries], freeze=config["freeze"])
    if report["formal_metrics_released"]:
        report["panels"] = summary(read(scoring / "details.json"), data["direct"])
        require(report["panels"]["all"]["scores"] == report["scores"], "Recomputed totals differ")
    write(out / "readout.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "confirm", "replay"))
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        stamp = prepare(Path("results") / NAME)
        print(len(stamp["requests"]), digest(stamp))
        return
    on13 = socket.gethostname().split(".")[0] == "node13"
    check = runner.node.check_host if on13 else runner.server.node
    check()
    out = (runner.node.RUNS if on13 else runner.server.host.HOT / "results") / NAME
    _, stamp = verify(out)
    if args.action == "verify":
        print(len(stamp["requests"]), digest(stamp))
        return

    def run(endpoint, tokenizer=None, client=None):
        return measure(out, endpoint, tokenizer, client)

    runner.serve_batch(args, out, run, on13, check)


if __name__ == "__main__":
    main()
