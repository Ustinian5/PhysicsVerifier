"""Recover historical representations offline. Keep unapproved rewrites out of the solver."""
import json
from collections import Counter
from pathlib import Path

from scripts import prepare_fixed33_solver as fixed
from scripts import skill_append
from scripts.expert_skill_transfer_study import base

vr, require = fixed.vr, fixed.require
read = vr.read
save = fixed.trial.sources.previous.immutable


def operations(bank):
    root = fixed.STUDY / "operation-author"
    prompt = Path("experiments/skill_transfer/operation_author.txt").read_text().strip()
    done = read(root / "complete.json")
    result = {}
    for key, original in bank.items():
        name = key + ".json"
        body = read(root / "requests" / name)
        path = root / "cards" / name
        rec = read(path)
        require(body["instructions"] == prompt and body["model"] == rec["model"] == "gpt-6.2-astra"
                and rec["source"] == key and vr.sha(path) == done[key]
                and vr.digest(body) == rec["request"] and not body["tools"]
                and len(body["input"]) == 1 and json.loads(body["input"][0]["content"]) == original,
                "Expert author input drift")
        raw, = [p for p in (root / "responses" / key).glob("*.json") if vr.sha(p) == rec["receipt"]]
        response = read(raw)["response"]
        text = "".join(p["text"] for m in response["output"] if m["type"] == "message"
                       for p in m["content"] if p["type"] == "output_text")
        require(response["model"] == rec["model"] and response["status"] == "completed"
                and base.checker.parse_json(text)["skills"] == rec["skills"], "Operation drift")
        card, = rec["skills"]
        result[key] = {k: card[k] for k in ("title", "text")}
    return result


def main():
    out, study, blind = fixed.OUT, fixed.STUDY, fixed.BLIND
    audit = read(out / "audit.json")
    draft = read(out / "draft.json")
    bank = read(Path("experiments/skill_transfer/operation_inputs.json"))
    ops = operations(bank)
    papers = read(study / "append-v1/bundle.json")
    compact = [skill_append.compact(p)["cards"] for p in papers]
    routes = {study / n / "checks": "original" for n in ("causal-original", "causal-local", "causal-execute")}
    routes.update({study / ("append-" + n) / "checks": "compact"
                   for n in ("compact", "novel", "residual", "witness")})
    routes.update({blind / "route_trace_20261206" / n: "compact" for n in ("compact", "witness")})
    deliveries, matched, ready = [], {}, []
    gold = blind / "gold_principle_trial"
    principles = read(gold / "principles.json")
    grades = read(gold / "applicability_review.json")["assessments"]
    for row, info, short in zip(draft["rows"], audit["rows"], compact, strict=True):
        sid, keys = info["original_id"], info["skills"]
        question = row["messages"][1]["content"]
        for folder, version in routes.items():
            messages = read(folder / "skill" / sid / "request.json")["request"]["messages"]
            body = json.loads(messages[-1]["content"])
            expected = short if version == "compact" else [bank[k] for k in keys]
            require(body["question"] == question and body["historical_skills"] == expected,
                    f"Material drift {folder} {sid}")
        path = study / "append-v1/checks/skill" / sid / "request.json"
        payload = json.loads(read(path)["request"]["messages"][-1]["content"])
        require(payload["question"] == question, "Question changed")
        for key, card in zip(keys, payload["historical_skills"], strict=True):
            require(fixed.card_id(card) == key, "Source changed")
            if "calculation" in card:
                require(card["calculation"] == ops[key], "Different expert operation")
                deliveries.append((row["index"], key))
        if sid in principles:
            matched[row["index"]] = dict(card=principles[sid], grade=grades[sid]["grade"])
        ready.append(dict(index=row["index"], id=row["id"], messages=row["messages"],
                          compact="\n\n".join(c["title"] + "\n" + c["test"] for c in short)))
    plan = dict(rows=ready, seeds=draft["seeds"])
    requests = fixed.trial.solver.jobs(plan, ("pure", "compact"))
    original = fixed.trial.solver.jobs(draft, fixed.ARMS)
    require(all(original[k] == v for k, v in requests.items() if k.endswith("-pure")), "Baseline drift")
    sources = {v["source"] for v in audit["authors"].values()}
    rules = {s: read(gold / "authors" / s / "cards.json")["cards"] for s in sources}
    summary = dict(checks=len(routes)*len(ready), routes={str(k.relative_to(blind)): v for k,v in routes.items()},
                   expert_operations=len(ops), delivered_operations=len({k for _, k in deliveries}),
                   delivered_papers=len({i for i, _ in deliveries}), deliveries=len(deliveries),
                   gold_sources=len(sources), gold_cards=sum(map(len, rules.values())),
                   gold_matches=dict(Counter(x["grade"] for x in matched.values())),
                   compact_requests=len(requests), fingerprint=vr.digest(requests))
    out = out / "archive"
    out.mkdir(exist_ok=True)
    save(out / "material_audit.json", dict(summary=summary, operations=ops, deliveries=[list(x) for x in deliveries],
                                          matched_rules={str(k): v for k, v in matched.items()}))
    save(out / "compact_candidate.json", plan)
    print(summary)


if __name__ == "__main__":
    main()
