"""Re-evaluate the two same-question leaf treatments from the full-reference author receipts."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

from scripts import run_original_solver as prior

rag, vr, old, solver = prior.rag, prior.vr, prior.old, prior.s
require, trial = prior.require, prior.t
ROOT = prior.ROOT.parent / "solver_original_reference_1211"
HISTORY = prior.full.author.HISTORICAL / "english_blind_verifier"
PARENT = "b3c143cad9756d094492c933a827f406e6d853cc720e75ac5c06f5c8fdc77c4f"
ARMS = ("rule120b", "treeexpert")
OFFICIAL = (prior.REFERENCE, "Marking criteria from the construction problem source")


def expert_reply(sid, key):
    """Resolve the response from the same first call used to assemble the expert RAG arm."""
    archive = HISTORY / "single_pass_expert_rag"
    name = sid + ".json"
    if (rag.ROOT / "rules" / name).exists():
        card = vr.read(rag.ROOT / "rules" / name)
        files = (rag.ROOT / "raw" / sid).glob("*.json")
        (path,) = [f for f in files if vr.sha(f) == card["receipt"]]
        receipt = vr.read(path)
        require(receipt["request_hash"] == card["request_hash"] == key, sid)
        return receipt["response"]
    if (archive / "author_reviews" / name).exists():
        receipt = vr.read(archive / "author_api/backup" / key / "response.json")
        response = receipt.get("response", receipt)
        require(
            vr.digest(response)
            == vr.read(archive / "author_reviews" / name)["first_response"],
            sid,
        )
        return response
    item = vr.read(archive / "archived_source_reviews.json")[sid]
    (trace,) = item["origin"]["trace"]
    require(trace["request"] == item["first_request"] == key, sid)
    folder = HISTORY / "expert_rag_small_library/expert_api" / key
    if folder.exists():
        require(vr.digest(vr.read(folder / "request.json")) == key, sid)
        response = vr.read(folder / "response.json")
    else:
        from scripts.run_expert_rag_on_node13 import Exchange

        transfer = Exchange(HISTORY / "expert_rag_paired/node13_handoff", 1)
        name = "author-" + key + ".bin"
        req = Path(
            "/slow_share2/zengzheni/PhysicsVerifier-huhengyuan/expert_rag_paired"
        )
        res = Path(
            "/slow_share2/huhengyuan/physicsverifier_results/qwen30b_step_verifier/expert_rag_paired"
        )
        require(vr.digest(transfer.get(req / name)) == key, sid)
        response = transfer.get(res / name)
    require(vr.digest(response) == trace["response"], sid)
    return response


def materials(row, binding, catalog, taxonomy):
    sid = row["id"]
    construction = HISTORY / "full_reference_units/construction"
    path = construction / "experiences" / (sid + ".json")
    require(vr.sha(path) == binding["receipt"], sid)
    experience = vr.read(path)
    (proof,) = experience["evidence"]
    raw_file = construction / proof["file"]
    raw = vr.read(raw_file)
    req = raw["request"]
    system, user = req["messages"]
    payload = json.loads(user["content"])
    require(
        vr.sha(raw_file) == proof["sha256"]
        and vr.digest(system["content"]) == rag.PROMPT
        and raw["response"]["model"] == req["model"]
        and req["model"].endswith("/gpt-oss-120b")
        and req["reasoning_effort"] == "medium"
        and req["max_tokens"] == 16384
        and payload["sample_id"] == sid
        and payload["question"] == row["messages"][1]["content"]
        and all(payload[k] and any(payload[k]) for k in OFFICIAL),
        sid,
    )
    for job in binding["jobs"]:
        if len(job) == 2:
            file = prior.ROOT.parent / "solver_fixed33_original/authors.json"
            skill = json.loads(vr.read(file)[job]["response"]["input"][0]["content"])
        else:
            skill = vr.read(
                HISTORY / "expert_skill_trial/writer_inputs" / (job + ".json")
            )
        fields = skill["historical_record"]["historical_submission"]
        require(
            all(
                fields[k] == payload[k]
                for k in (*OFFICIAL, "question", "prediction_lines")
            )
            and all(fields[k] == payload[k] for k in fields),
            sid,
        )
    body = {
        "model": prior.full.author.MODEL,
        "instructions": system["content"],
        "input": [user],
        "reasoning": {"effort": "medium"},
        "tools": [],
        "max_output_tokens": 16384,
        "store": False,
        "stream": True,
    }
    key = vr.digest(body)
    require(key == binding["request"], sid)
    expert = expert_reply(sid, key)
    require(
        expert["model"] == body["model"] and expert["reasoning"]["effort"] == "medium",
        sid,
    )
    content = "".join(
        part["text"]
        for message in expert["output"]
        if message["type"] == "message"
        for part in message["content"]
        if part["type"] == "output_text"
    )
    parsed = trial.sources.parse_json(content.strip())
    authored = prior.full.author.extraction.normalize_120b_experience(
        parsed,
        sample={
            "id": sid,
            "question": payload["question"],
            "prediction": "".join(line["text"] for line in payload["prediction_lines"]),
        },
        taxonomy=taxonomy,
        max_rules_per_sample=payload["max_rules_per_sample"],
        legacy_symbolic=False,
    )
    require(
        rag.visible(experience["value"]["semantic_audit"])
        == json.loads(row["rag120b"])["historical_library_case"]["historical_review"]
        and rag.normalize(expert, body)
        == json.loads(row["ragexpert"])["historical_library_case"]["historical_review"],
        sid,
    )

    def texts(cards):
        return [tuple(c[k] for k in prior.FIELDS) for c in cards]

    leaves = [leaf for leaf in catalog["rules"] if leaf["sample_ids"] == [sid]]
    require(
        sorted(texts(leaves)) == sorted(texts(experience["value"]["experience_rules"])),
        sid,
    )
    record = {
        "source": sid,
        "production_response": proof["sha256"],
        "expert_response": vr.digest(expert),
        "author_request": key,
        "official": {k: vr.digest(payload[k]) for k in OFFICIAL},
        "leaves": [l["rule_id"] for l in leaves],
        "expert_count": len(authored["experience_rules"]),
    }
    return prior.rules(leaves), prior.rules(authored["experience_rules"]), record


def prepare():
    parent = prior.ROOT / "plan.json"
    require(vr.sha(parent) == PARENT, "Parent changed")
    panel = vr.read(parent)
    reg = vr.read(prior.ROOT / "registration.json")
    require(
        vr.sha(prior.ROOT / "registration.json") == panel["registration"],
        "Changed registration",
    )
    unit = HISTORY / "full_reference_units"
    bundle = vr.read(unit / "libraries/tree_bundle.json")
    taxonomy = vr.read(unit / "construction/taxonomy.json")
    rows, evidence = [], []
    for row in panel["rows"]:
        prod, expert, record = materials(
            row, reg["review"][row["id"]], bundle, taxonomy
        )
        rows.append(
            {
                "index": row["index"],
                "id": row["id"],
                "messages": row["messages"],
                "rule120b": prod,
                "treeexpert": expert,
            }
        )
        evidence.append(record)
    old.save(ROOT / "sources.json", evidence)
    plan = dict(
        rows=rows,
        prior=PARENT,
        sources=vr.sha(ROOT / "sources.json"),
        **{k: panel[k] for k in ("seeds", "shards", "judge", "rubric")},
    )
    require(len(old.jobs(plan, ARMS)) == 54, "Missing treatment")
    old.save(ROOT / "plan.json", plan)


def score(plan):
    parent = vr.read(prior.ROOT / "plan.json")
    require(
        vr.sha(prior.ROOT / "plan.json") == plan["prior"] == PARENT
        and all(parent[k] == plan[k] for k in ("judge", "rubric", "seeds"))
        and old.jobs(parent, ("pure",)) == old.jobs(plan, ("pure",))
        and vr.sha(prior.ROOT / "grades.json")
        == vr.read(prior.ROOT / "result.json")["grades"],
        "Parent drift",
    )
    answers = rag.first.replay(prior.ROOT, parent, prior.ARMS)
    added = rag.first.replay(ROOT, plan, ARMS)
    require(len(added) == 54 and set(added) <= set(answers), "Replacement scope drift")
    answers.update(added)
    values = {
        a: [
            [answers[f"{i}-{seed}-{a}"] for seed in plan["seeds"]] for i in range(1, 10)
        ]
        for a in prior.ARMS
    }
    stats = {a: trial.paired(values["pure"], values[a]) for a in prior.ARMS[1:]}
    adjusted = 0
    for j, (pv, a) in enumerate(
        sorted((v["exact_two_sided_p"], a) for a, v in stats.items())
    ):
        adjusted = max(adjusted, min(1, (len(stats) - j) * pv))
        stats[a]["holm_p"] = adjusted
    counts = {a: list(map(sum, v)) for a, v in values.items()}
    old.save(
        ROOT / "result.json",
        {
            "correct": {a: sum(v) for a, v in counts.items()},
            "total": 27,
            "counts": counts,
            "vs_pure": stats,
            "grades": vr.sha(ROOT / "grades.json"),
            "parent_grades": vr.sha(prior.ROOT / "grades.json"),
            "plan": vr.sha(ROOT / "plan.json"),
            "sources": plan["sources"],
        },
    )


def main():
    stage, key, attempt, mode, gpu = sys.argv[1:]
    solver.check_host()
    path = prior.ROOT / "plan.json" if stage == "prepare" else ROOT / "plan.json"
    require(mode in ("run", "confirm") and vr.sha(path) == key, "Input changed")
    sig = vr.digest(
        [
            stage,
            key,
            gpu,
            vr.sha(Path(__file__)),
            vr.sha(ROOT / "grades.json") if stage == "score" else None,
        ]
    )
    directory = ROOT / stage

    def action(folder):
        if stage == "prepare":
            prepare()
        elif stage == "score":
            score(vr.read(path))
        else:
            plan = vr.read(path)
            with (
                patch.multiple(trial, OUT=ROOT, ARMS=ARMS),
                patch.object(solver, "jobs", old.jobs),
            ):
                if stage == "collect":
                    trial.collect(plan)
                else:
                    require(
                        stage in {"shard" + k for k in plan["shards"]},
                        "Unregistered stage",
                    )
                    trial.solve(folder, directory, plan, int(stage[-1]), int(gpu))

    solver.detached(
        directory,
        int(attempt),
        sig,
        action,
        mode == "confirm",
        check_host=solver.check_host,
    )


if __name__ == "__main__":
    main()
