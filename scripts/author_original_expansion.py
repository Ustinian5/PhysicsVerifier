"""Issue matched original skill packets to the local 120B and the in-chat expert."""

import json
import sys
import time
from pathlib import Path

from scripts import prepare_original_expansion as sources

vr, require, prior = sources.vr, sources.require, sources.prior
save = prior.old.save
LOCAL = sources.LOCAL / "authoring"
ROOT = sources.ROOT / "authoring"


def has_quote(value, quote):
    if isinstance(value, dict):
        return any(has_quote(v, quote) for v in value.values())
    if isinstance(value, list):
        return any(has_quote(v, quote) for v in value)
    return isinstance(value, str) and " ".join(quote.split()) in " ".join(value.split())


def prepare():
    base = LOCAL / "auxiliary"
    prereg = vr.read(base / "pre_registration.json")
    verification = vr.read(base / "verification.json")
    require(verification["pre_registration_sha256"] == vr.sha(base / "pre_registration.json")
            and verification["verified_history_inputs_sha256"] == vr.sha(base / "verified_history_inputs.json"),
            "Changed auxiliary problem registry")
    gold = prior.fixed.BLIND / "gold_principle_trial"
    historical = vr.read(gold / "registration.json")
    pool = vr.read(sources.LOCAL / "source_pool.json")["sources"]
    distil = LOCAL / "distil"
    indexed = vr.read(distil / "historical_packets.json")
    extra = {v["source"]: indexed[k] for k, v in vr.read(distil / "bindings.json").items()}
    writers = prior.fixed.BLIND / "expert_skill_trial/authoring"
    api = vr.read(next((writers / "api/primary").glob("*/request.json")))
    template = vr.read(next((writers / "production").glob("*/request.json")))["request"]
    require(api["model"] == "gpt-6.2-astra"
            and vr.digest(api["instructions"]) == "b3fc400aa6734a1bb993555b163842d78be2c1c095e32d84f057912b45dbc6fd"
            and api["instructions"] == template["messages"][0]["content"]
            and api["reasoning"]["effort"] == template["reasoning_effort"] == "medium"
            and api["max_output_tokens"] == template["max_tokens"] == 8192, "Original writer changed")
    jobs, decisions = {}, {}
    for target, options in prereg["by_target"].items():
        folder = base / "selector" / target
        request = vr.read(folder / "request.json")
        result = vr.read(folder / "response.json")
        receipt = vr.read(folder / "receipt.json")
        require(request["instructions"] == historical["selection"]
                and set(result) == {"choice", "source_check", "target_check", "reason"}
                and receipt["request_sha256"] == vr.sha(folder / "request.json")
                and receipt["response_sha256"] == vr.sha(folder / "response.json")
                and receipt["model_requested"] == "gpt-6.2-astra" and receipt["reasoning_effort"] == "medium"
                and receipt["route"] == "conversation_subagent", target)
        choice = result["choice"]
        decisions[target] = dict(request=vr.sha(folder / "request.json"), response=vr.sha(folder / "response.json"),
                                 receipt=vr.sha(folder / "receipt.json"), job=None)
        if choice is None:
            continue
        cards = request["input"]["candidates"]
        require(type(choice) is int and 0 <= choice < len(cards) and cards[choice]["index"] == choice, target)
        pick = cards[choice]
        sid = pick["source"]
        if not any(c["source"] == sid and c["root"] == pick["designated"]["root_id"] for c in options["candidates"]):
            continue
        if sid in historical["history"]:
            history = vr.read(gold / "source_inputs" / (sid + ".json"))
            require(vr.digest(history) == historical["history"][sid], sid)
        else:
            history = extra[sid]
        submitted = history["historical_submission"]
        require(set(submitted) == (set(pool[sid]["submission"]) - {"sample_id", "topics", "max_rules_per_sample"})
                and all(pool[sid]["submission"][k] == v for k, v in submitted.items()), sid)
        quote = pick["card"]["support_quote"]
        require(len(quote.strip()) >= 6 and has_quote(history, quote), sid)
        packet = dict(historical_record=history, highlighted_source_passage=quote)
        job = vr.digest(packet)
        content = json.dumps(packet, ensure_ascii=False).replace("<|", "\\u003c|")
        user = dict(role="user", content=content)
        chat = dict(template, messages=[template["messages"][0], user])
        expert = dict(api, input=[user])
        jobs[job] = dict(source=sid, chat=chat, expert=expert)
        decisions[target]["job"] = job
        save(LOCAL / "expert_inputs" / (job + ".json"), expert)
    save(LOCAL / "writer_jobs.json", dict(jobs=jobs, decisions=decisions))
    print(len(jobs), len({i["source"] for i in jobs.values()}), vr.sha(LOCAL / "writer_jobs.json"))


def production(fp, attempt, mode):
    solver = prior.s
    solver.check_host()
    path = ROOT / "writer_jobs.json"
    require(vr.sha(path) == fp and mode in {"run", "confirm"}, "Writer requests changed")
    signature = vr.digest([fp, attempt, vr.sha(Path(__file__))])
    directory = ROOT / "production"

    def author(folder):
        jobs = vr.read(path)["jobs"]
        while any(not (directory / "cards" / (key + ".json")).exists() for key in jobs):
            require(not (directory / "STOP").exists(), "Stopped waiting for a writer GPU")
            snap = solver.host.resources()
            require(snap["disk_free_bytes"] > 10**10, "Insufficient space")
            available = dict(snap, gpus=[g for g in snap["gpus"] if int(g[0]) in (4, 5, 6, 7)])
            if solver.host.idle_card(available):
                prior.t.sources.production(folder, directory, jobs, signature)
                return
            # Only the pending CPU supervisor polls; the model is started by production on a free card.
            vr.atomic(folder / "queue.json", {"state": "waiting_for_idle_card", "time": time.time()})
            time.sleep(15)

    solver.detached(directory, int(attempt), signature, author, mode == "confirm", check_host=solver.check_host)


def assemble():
    table = vr.read(LOCAL / "writer_jobs.json")["jobs"]
    skills, missing = {}, {}
    for job, spec in sorted(table.items()):
        p = LOCAL / "production/cards" / (job + ".json")
        production = vr.read(p)
        expert_file = LOCAL / "expert" / job / "response.json"
        receipt = vr.read(expert_file.parent / "receipt.json")
        expert = vr.read(expert_file)
        require(production["request"] == vr.digest(spec["chat"])
                and production["receipt"] == vr.sha(LOCAL / "production/raw" / (job + ".json"))
                and vr.read(LOCAL / "expert_inputs" / (job + ".json")) == spec["expert"]
                and receipt["request_sha256"] == vr.sha(LOCAL / "expert_inputs" / (job + ".json"))
                and receipt["response_sha256"] == vr.sha(expert_file)
                and receipt["model_requested"] == spec["expert"]["model"]
                and receipt["reasoning_effort"] == "medium" and receipt["route"] == "conversation_subagent", job)
        sid = spec["source"]
        entry = skills.setdefault(sid, dict(skill120b=[], skillexpert=[], jobs=[]))
        entry["jobs"].append(dict(id=job, production=vr.sha(p), expert=vr.sha(expert_file)))
        for record, arm in ((production, "skill120b"), (expert, "skillexpert")):
            cards = record["skills"]
            if not cards:
                missing.setdefault(sid, {}).setdefault(arm, []).append(job)
                continue
            require(len(cards) == 1 and set(cards[0]) == {"title", "text"}
                    and all(isinstance(v, str) and v.strip() for v in cards[0].values()), job)
            entry[arm].append(cards[0]["title"] + "\n" + cards[0]["text"])
    available = {sid: dict(jobs=item["jobs"], **{a: "\n\n".join(item[a]) for a in ("skill120b", "skillexpert")
                                                if a not in missing.get(sid, {})}) for sid, item in skills.items()}
    deliveries = {sid: v for sid, v in available.items() if sid not in missing}
    save(LOCAL / "paired_skills.json", deliveries)
    save(LOCAL / "available_skills.json", available)
    save(LOCAL / "unpaired_sources.json", missing)
    print(len(deliveries), len(missing))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "production":
        production(*sys.argv[2:])
    elif sys.argv[1] == "assemble":
        assemble()
    else:
        raise SystemExit("Use prepare, production or assemble")
