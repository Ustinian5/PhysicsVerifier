"""Prepare blinded development inputs only. No inference, reference solutions or prior diagnoses."""
import json
import random
from pathlib import Path

from scripts import timed_retrieval_runtime as fixed

vr = fixed.vr
OUT = Path("results/dimension_execution")
PAIRS = Path("experiments/skill_causality/focus_pairs.json")
PROMPTS = Path("experiments/dimension_execution")
BLOCK = 24
PILOT = {8, 16, 20}


def messages(stage, paper, note=None, ids=None):
    data = dict(paper)
    if note:
        data["historical_note"] = note
    if ids is not None:
        data["assigned_ids"] = ids
    return [dict(role="system", content=(PROMPTS / (stage+".txt")).read_text()),
            dict(role="user", content=json.dumps(data, ensure_ascii=False))]


def windows(ids):
    return [ids[i:i+BLOCK] for i in range(0, len(ids), BLOCK)]


def execution_batches(planning_messages, result):
    """Fail visibly on missing rows. No labels or author note in executor context."""
    data = json.loads(planning_messages[1]["content"])
    data.pop("historical_note", None)
    assigned = data.pop("assigned_ids", None)
    passages = dict(data["student_passages"])
    seen, tasks = set(), []
    for row in result["plan"]:
        i = row["id"]
        fixed.require(type(i) is int and i in passages and i not in seen, "Bad or repeated passage")
        seen.add(i)
        fixed.require(isinstance(row["tasks"], list) and
                      (bool(row["tasks"]) or (isinstance(row["skip"], str) and row["skip"].strip())),
                      "Unexplained skip")
        for n, task in enumerate(row["tasks"]):
            fixed.require(task["quote"].strip() and task["quote"] in passages[i]
                          and task["compare"].strip() and set(task["definition_ids"]) <= passages.keys(),
                          "Unbound task")
            tasks.append(dict(id=i, task_id=f"{i}.{n}", **{k:task[k] for k in
                              ("quote","compare","definition_ids")}))
    fixed.require(assigned is None or seen == set(assigned), "Incomplete assigned range")
    return [messages("execute", dict(data, tasks=tasks[j:j+8])) for j in range(0,len(tasks),8)]


def check_returns(batch, result):
    tasks = json.loads(batch[1]["content"])["tasks"]
    expected = {q["task_id"]:q for q in tasks}
    checks = result["checks"]
    fixed.require(len(checks)==len(tasks) and {x["task_id"] for x in checks}==set(expected),
                  "Missing or duplicated execution")
    for x in checks:
        spec = expected[x["task_id"]]
        fixed.require(x["id"]==spec["id"] and x["quote"]==spec["quote"]
                      and x["verdict"] in {"incompatible","compatible","uncertain","not_applicable"}
                      and x["dimensions"].strip(), "Unbound result")


def prepare():
    from scripts import prepare_fixed33_solver as fixed
    original = fixed.OUT / "original"
    spec = vr.read(original / "authors.json")["17"]
    receipt = vr.read(original / "cards/17.json")
    fixed.require(receipt["request"] == vr.digest(spec["response"]) and
                  any(vr.sha(p) == receipt["receipt"] for p in (original/"raw/17").glob("*.json")),
                  "Wrong original author receipt")
    card, = receipt["skills"]
    pairs = [dict(x) for x in vr.read(PAIRS) if x["skill"] == spec["original"]]
    audit = vr.read(fixed.OUT / "audit.json")
    fixed.require(vr.digest([x["skills"] for x in audit["rows"]]) == fixed.DELIVERIES,
                  "Prior pairing changed")
    jobs, labels, blocks = {}, {}, {}
    for i in sorted({x["i"] for x in pairs}):
        entry = audit["rows"][i]
        fixed.require(not entry["isolation_hits"] and spec["original"] in entry["skills"],
                      "Unverified pair")
        path = fixed.STUDY / "append-witness/checks/skill" / entry["original_id"] / "request.json"
        data = json.loads(vr.read(path)["request"]["messages"][-1]["content"])
        paper = {k: data[k] for k in ("question", "context", "student_passages")}
        passages = dict(paper["student_passages"])
        fixed.require(list(passages) == list(range(1, len(passages)+1)), "Bad passage sequence")
        subset = [x for x in pairs if x["i"] == i]
        if i == 9:
            subset[0].update(control=67, check="Effusive particle rate has dimension 1/time.")
        marked = [x[key] for x in subset for key in ("target", "control")]
        fixed.require(len(marked) == len(set(marked)) and all(passages[k] for k in marked),
                      "Invalid probes")
        random.Random(1209+i).shuffle(marked)
        labels[i] = dict(source=vr.sha(path), length=len(passages), probes=subset)
        for arm, note in [("title", {"title": card["title"]}), ("body", card)]:
            jobs[f"located-{i}-{arm}"] = messages("audit", paper, note, marked)
            jobs[f"direct-{i}-{arm}"] = messages("audit", paper, note)
            jobs[f"plan-{i}-{arm}"] = messages("plan", paper, note)
            if i in PILOT:
                blocks[i] = windows(list(passages))
                for j, ids in enumerate(blocks[i]):
                    jobs[f"block-{i}-{j}-{arm}"] = messages("plan", paper, note, ids)
    fixed.require(len(labels)==9 and len(pairs)==11, "Panel changed")
    manifest = dict(jobs={k:vr.digest(v) for k,v in jobs.items()}, blocks=blocks,
                    executor=vr.sha(PROMPTS/"execute.txt"), labels=vr.digest(labels))
    for name, obj in [("offline_labels", labels), ("requests", jobs), ("manifest", manifest)]:
        vr.atomic(OUT / (name+".json"), obj)
    print(len(labels), len(pairs), sum(map(len, blocks.values())), len(jobs), vr.sha(OUT/"manifest.json"))


if __name__ == "__main__":
    prepare()
