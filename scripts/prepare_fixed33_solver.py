"""Offline only. Recover the original 9 + 24 first-answer pilot and audit reuse."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts import run_solver_five_way as trial

vr, require = trial.vr, trial.require
ROOT = Path("results/qwen30b_step_verifier")
BLIND = ROOT / "english_blind_verifier"
STUDY = BLIND / "skill_transfer_study_20261205"
OUT = Path("results/solver_fixed33_1208")
PRIOR = Path("results/solver_33_1208")
ARMS = ("pure", "skillexpert")
QUESTIONS = "e9dbee422386030d70903751f9f843416192eb2c9d1174db4f31e30a6d5c5ef1"
DELIVERIES = "620286ebd1db1d35a7fd32bbbaa332922ec4184f047d725bcb138e0eb624d5fa"


def card_id(card):
    body = {k: card[k] for k in ("title", "text")}
    return hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()).hexdigest()


def authors(active):
    base = BLIND / "expert_skill_trial"
    routes = {r["job"]: r["source"] for r in vr.read(base / "routes.json").values()}
    found, pending = {}, {}
    expert_inputs = {vr.digest(req): req for path in (base / "authoring/api/primary").glob("*/request.json")
                     if (req := vr.read(path))}
    template = None
    for job, pair in vr.read(base / "banks.json").items():
        path = base / "authoring/production" / job / "request.json"
        prod = vr.read(path)["request"]
        require(vr.sha(path) == pair["production"]["request"], "Writer input drift")
        req = expert_inputs[pair["expert"]["request"]]
        require(prod["messages"] == [dict(role="system", content=req["instructions"]), *req["input"]]
                and prod["reasoning_effort"] == req["reasoning"]["effort"]
                and prod["max_tokens"] == req["max_output_tokens"], "Unmatched historical writers")
        settings = {k: v for k, v in prod.items() if k not in ("messages", "reasoning_effort", "max_tokens")}
        if template is None:
            template = settings
        require(settings == template, "Mixed 120B settings")
        for card in pair["expert"]["skills"]:
            if card_id(card) in active:
                found[card_id(card)] = dict(batch=base.name, source=routes[job],
                                            prompt=vr.digest(prod["messages"][0]["content"]),
                                            paired=bool(pair["production"]["skills"]))
    for name in ("source-supplements", "additional-sources"):
        folder = STUDY / name
        jobs = vr.read(folder / "freeze.json")["jobs"]
        for path in sorted((folder / "cards").glob("*.json")):
            record = vr.read(path)
            for card in record["skills"]:
                key = card_id(card)
                if key not in active:
                    continue
                packet = folder / "requests" / path.name
                req = vr.read(packet)
                require(record["request"] in (vr.digest(req), vr.sha(packet)), "Expert input drift")
                body = dict(template, messages=[dict(role="system", content=req["instructions"]),
                                            *req["input"]], reasoning_effort=req["reasoning"]["effort"],
                            max_tokens=req["max_output_tokens"])
                raw = Path("results/solver_matched_1208/writer_raw") / (vr.digest(body) + ".json")
                paired = False
                if raw.exists():
                    saved = vr.read(raw)
                    require(saved["request"] == body, "120B writer mismatch")
                    cards = json.loads(saved["response"]["choices"][0]["message"]["content"])["skills"]
                    paired = any(x["source_error"] == card["source_error"] for x in cards)
                else:
                    pending[vr.digest(body)] = body
                found[key] = dict(batch=name, source=jobs[path.stem]["source"],
                                  prompt=vr.digest(req["instructions"]), paired=paired)
    require(set(found) == active, "Unbound original skill")
    return found, pending


def main():
    papers = vr.read(STUDY / "append-v1/bundle.json")
    cross = vr.read(BLIND / "route_trace_20261206/data.json")["papers"]
    questions = [{k: p["row"][k] for k in ("id", "question")} for p in papers]
    links = [[card_id(c) for c in p["cards"]] for p in papers]
    require(vr.digest(questions) == QUESTIONS and vr.digest(links) == DELIVERIES, "Frozen pilot changed")
    bank = vr.read(Path("experiments/skill_transfer/operation_inputs.json"))
    require({x for group in links for x in group} == set(bank)
            and all(card_id(v) == k for k, v in bank.items()), "Unexpected skill")
    sources, pending = authors(set(bank))
    screen = ROOT / "corrected/source_screen"
    variants = {x["id"]: x["variants"] for x in vr.read(screen / "references_private.json")["references"]}
    inventory = {x["id"]: x["question"] for x in vr.read(ROOT / "source_question_inventory.json")["questions"]}
    legacy = {x["id"]: x for x in vr.read(ROOT / "aligned_old99/evaluation/inputs.json")}
    answers = vr.read(ROOT / "step_exam_reference/source_answers.json")["answers"]
    history = [{"id": s, "question": inventory[s]} for s in {v["source"] for v in sources.values()}]
    guard = trial.FamilyScreen(history + vr.read(screen / "split.json")["build"]
                               + vr.read(ROOT / "hipho_overlap_audit.json")["question_references"])
    rows, judge, audit = [], [], []
    for n, (q, group, peer) in enumerate(zip(questions, links, cross, strict=True), 1):
        sid = q["id"]
        require(not peer["row"]["context"] and all(peer["row"][k] == v for k, v in q.items())
                and [bank[k]["title"] for k in group] == [x["title"] for x in peer["cards"]],
                "Pilot records disagree")
        if n <= 9:
            require(inventory[sid] == q["question"], "Reserve binding changed")
            choices = [v["value"] for v in variants[sid]]
            ref = choices[0]
            if len(choices) > 1:
                require(n == 9 and choices == [ref, [r"\boxed{" + ref[0] + "}"]], "Reference conflict")
        else:
            item, label = legacy[sid], answers[sid]
            require(vr.digest(item) == label["input_sha256"] and not item["context"]
                    and q["question"] == item["question"], "Legacy binding changed")
            sid, ref = label["source_id"], label["label"]
        require(any(ref), "Empty reference")
        text = "\n\n".join(bank[k]["title"] + "\n" + bank[k]["text"] for k in group)
        rows.append(dict(index=n, id=sid, messages=trial.solver_messages(q), skillexpert=text))
        judge.append(dict(index=n, question=q["question"], reference=ref))
        audit.append(dict(index=n, original_id=q["id"], source=sid, skills=group,
                          isolation_hits=guard.matches(q)))
    require(len(set(x["id"] for x in rows)) == 33, "Duplicate source")
    plan = dict(rows=rows, seeds=list(trial.SEEDS))
    requests = trial.solver.jobs(plan, ARMS)
    previous = {}
    for folder in (trial.ORIGINAL_OUT, trial.REUSE_OUT):
        prior = vr.read(PRIOR / folder.name / "plan.json")
        previous.update({vr.digest(v): k for k, v in trial.solver.jobs(prior, ARMS).items()})
    reuse = {k: previous[vr.digest(v)] for k, v in requests.items() if vr.digest(v) in previous}
    report = dict(questions=len(rows), unique_skills=len(bank), deliveries=sum(map(len, links)),
                  batches=dict(Counter(v["batch"] for v in sources.values())),
                  prompts=len({v["prompt"] for v in sources.values()}),
                  paired_120b=sum(v["paired"] for v in sources.values()),
                  missing_120b_requests=len(pending), isolation_hits=[x["index"] for x in audit if x["isolation_hits"]],
                  candidate_reuse=dict(Counter(x.split("-")[-1] for x in reuse)),
                  requests=len(requests), request_digest=vr.digest(requests))
    print(json.dumps(report, indent=2))
    OUT.mkdir(exist_ok=True)
    for name, data in {"audit": dict(rows=audit, authors=sources, candidates=reuse),
                       "missing_120b": pending, "summary": report, "judge_questions": judge,
                       "draft": plan}.items():
        trial.sources.previous.immutable(OUT / (name + ".json"), data)


if __name__ == "__main__":
    main()
