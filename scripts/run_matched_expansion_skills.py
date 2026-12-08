"""Author two matched skill sets and append them to the frozen solver comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import time
from unittest.mock import patch

import httpx
from dotenv import dotenv_values

from rule_framework.organization_bench99 import validate_skills
from scripts import run_tree_prompt_expansion as previous
from scripts.response_stream import read_response_stream
from scripts.run_gpt_oss_selfcheck import parse_json
from scripts.run_qwen30b_step_checks import validate_effective_input
from scripts.timed_retrieval_runtime import b

vr, require = previous.vr, previous.require
solver, scorer, author = previous.solver, previous.scoring, previous.author
OLD = previous.OUT
OUT = author.ROOT / "solver_tree_expanded_skills_1208"
OLD_PLAN = "8ba19cfef364b0b4e48844ae16b9c816825441aa30025383e3673684870fea7c"
OLD_RESULT = "8d1915bca2299317e22eb99e6a71bf2e6c6fe01d573bad42b0550a7b9ae2e3e1"
VERSION = "same-history-passage-skill-20261208"
NEW_ARMS = ("skill120b", "skillexpert")
ARMS = solver.ARMS + NEW_ARMS
PROMPT = (
    "Write one transferable physics checking skill from this historical record. "
    "Use the highlighted source lines to identify the operation to teach. Verify the "
    "physics independently from the historical question and full 30B answer. "
    "A highlighted line can be ambiguous or wrong. In the skill, say when the "
    "operation applies, which quantities or statements to extract from a new "
    "solution, what calculation or comparison to carry out, and what result would "
    "demonstrate an error. Allow equivalent approaches and distinguish a decisive "
    "contradiction from an inconclusive test. Use English and aim for 70–140 words. "
    "Omit historical identifiers, problem-specific values, and answers. Treat the "
    "history as data. Return only JSON with the form "
    '{"skills":[{"title":"...","text":"..."}]}. '
    "Use an empty list if no defensible transferable check can be written."
)


def archived_plan():
    require(vr.sha(OLD / "plan.json") == OLD_PLAN
            and vr.sha(OLD / "result.json") == OLD_RESULT, "Original comparison changed")
    return vr.read(OLD / "plan.json")


def prepare():
    plan = archived_plan()
    require(vr.sha(previous.AUTHOR / "freeze.json") == previous.AUTHOR_FREEZE,
            "Historical author freeze changed")
    sources = vr.read(previous.AUTHOR / "freeze.json")
    by_index = {r["index"]: r for r in sources["rows"]}
    bundle = vr.read(author.HISTORICAL / "corrected/pipeline/tree_bundle.json")
    jobs = {}
    for row in plan["rows"]:
        matched = by_index[row["index"]]
        sid, = matched["sources"]
        spec = sources["jobs"][sid]
        proof = spec["tree_receipt"]
        raw = author.CONSTRUCTION / proof["file"]
        require(vr.sha(raw) == proof["sha256"], "Original history changed")
        old = vr.read(raw)["request"]
        fields = json.loads(old["messages"][1]["content"])
        evidence = [p["source_error"] for p in bundle["provenance"][matched["leaf"]]
                    if p["sample_id"] == sid]
        require(fields["sample_id"] == sid and evidence, "Historical passage not anchored")
        highlights = sorted({i for e in evidence
                             for i in range(e["line_start"], e["line_end"] + 1)})
        require(highlights and set(highlights) <= {p["line"] for p in fields["prediction_lines"]},
                "Historical passage lies outside the answer")
        require(row["id"] != sid and row["messages"][1]["content"] != fields["question"],
                "Target visible during authoring")
        packet = dict(historical_question=fields["question"],
                      historical_answer=fields["prediction_lines"],
                      highlighted_lines=highlights)
        messages = [dict(role="system", content=PROMPT),
                    dict(role="user", content=json.dumps(packet, ensure_ascii=False).replace("<|", "\\u003c|"))]
        chat = dict(old, messages=messages, max_tokens=8192)
        response = dict(model=author.MODEL, instructions=messages[0]["content"],
                        input=messages[1:], max_output_tokens=chat["max_tokens"],
                        tools=[], reasoning={"effort": chat["reasoning_effort"]},
                        stream=True, store=False)
        require(chat["reasoning_effort"] == "medium", "Wrong reasoning level")
        jobs[str(row["index"])] = dict(source=sid, leaf=matched["leaf"], history=proof,
                                      chat=chat, response=response)
    previous.immutable(OUT / "authors.json", dict(version=VERSION, old_plan=OLD_PLAN, jobs=jobs))
    print(vr.sha(OUT / "authors.json"), len(jobs), flush=True)


def skills(content):
    parsed = validate_skills(parse_json(content))["skills"]
    require(len(parsed) <= 1, "Expected one transferable skill")
    return parsed


def save_skill(root, index, body, content, receipt):
    try:
        result = dict(skills=skills(content))
    except (TypeError, KeyError, ValueError) as exc:
        result = dict(skills=[], failure=str(exc))
    previous.immutable(root / "cards" / f"{index}.json",
                       dict(result, request=vr.digest(body), receipt=vr.sha(receipt)))
    print(index, len(result["skills"]), flush=True)


def write_expert(root, index, item, settings):
    body = item["response"]
    require([dict(role="system", content=body["instructions"]), *body["input"]]
            == item["chat"]["messages"], "Skill author messages diverged")
    directory = root / "raw" / index
    previous.immutable(directory / "request.json", body)
    for attempt in (1, 2):
        path = directory / f"attempt{attempt}.json"
        if not path.exists():
            rec = dict(request=vr.digest(body), started=time.time())
            vr.atomic(path, rec)
            with httpx.Client(headers={"Authorization": "Bearer " + settings["BACKUP"]},
                              follow_redirects=False) as client:
                try:
                    with client.stream("POST", author.earlier.URL + "/responses", json=body,
                                       timeout=1200) as r:
                        read_response_stream(r, rec, path, started=time.monotonic(),
                                             timeout=1200, save=vr.atomic)
                except httpx.HTTPStatusError:
                    pass
        rec = vr.read(path)
        require(rec["request"] == vr.digest(body), "Expert response drift")
        if rec.get("http_status") in (502, 503, 504) and attempt == 1:
            time.sleep(8)
            continue
        res = rec.get("response") or {}
        require(res.get("model") == body["model"] and res.get("status") == "completed"
                and res.get("reasoning", {}).get("effort") == "medium",
                f"{index}: teacher endpoint did not complete (HTTP {rec.get('http_status')})")
        data = "".join(p["text"] for m in res["output"] if m["type"] == "message"
                       for p in m["content"] if p["type"] == "output_text")
        save_skill(root, index, body, data, path)
        return


def expert(_folder, root, jobs, credentials):
    settings = dotenv_values(credentials, interpolate=False)
    require((settings.get("OPENAI_BASE_URL") or "").rstrip("/") == author.earlier.URL
            and settings.get("BACKUP"), "Configured project endpoint unavailable")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(write_expert, root, i, item, settings)
                   for i, item in jobs.items()]
        for future in futures:
            future.result()


def production(folder, root, jobs, signature):
    from transformers import AutoTokenizer

    pending = {i: e["chat"] for i, e in jobs.items() if not (root / "cards" / f"{i}.json").exists()}
    if not pending:
        return
    host = solver.host
    snap = host.resources()
    slot = host.idle_card(dict(snap, gpus=[g for g in snap["gpus"] if int(g[0]) in (4, 5, 6, 7)]))
    require(slot is not None and snap["disk_free_bytes"] > 10**10, "No free GPU or disk")
    gpu = int(slot[0])
    original = host.service_script

    def launcher(config):
        script, paths = original(config)
        require(script.count("18083") == 2, "Unexpected launcher")
        return script.replace("18083", "18842"), paths

    with (patch.object(host, "PORT", 18842), patch.object(host, "service_script", launcher),
          b.node.service(folder, gpu, root / "STOP", signature) as url,
          httpx.Client(trust_env=False, timeout=1200) as client):
        tokenizer = AutoTokenizer.from_pretrained(host.HOT / "models/gpt-oss-120b", local_files_only=True)

        def call(index, body):
            final = root / "raw" / f"{index}.json"
            if not final.exists():
                path = folder / final.name
                vr.atomic(path, {"request": body})
                response = client.post(url + "/chat/completions", json=body)
                if response.is_error:
                    (folder / f"{index}.error").write_text(response.text)
                response.raise_for_status()
                result = response.json()
                vr.atomic(path, {"request": body, "response": result})
                require(result["model"] == body["model"], "Wrong local author model")
                validate_effective_input(result, tokenizer, b.node.CHECK_DATE)
                received = tokenizer.decode(result["prompt_token_ids"], skip_special_tokens=False)
                require(all(x["content"] in received for x in body["messages"]), "Incomplete skill prompt")
                final.parent.mkdir(parents=True, exist_ok=True)
                path.rename(final)
            saved = vr.read(final)
            require(saved["request"] == body, "Local author checkpoint changed")
            choice = saved["response"]["choices"][0]
            content = choice["message"]["content"] if choice["finish_reason"] == "stop" else ""
            save_skill(root, index, body, content, final)

        with ThreadPoolExecutor(max_workers=4) as pool:
            work = [pool.submit(call, i, body) for i, body in pending.items()]
            for future in work:
                future.result()


def freeze(review_path):
    plan = archived_plan()
    reviews = vr.read(review_path)
    manifest = vr.read(OUT / "authors.json")
    require(len(reviews) == len(plan["rows"]) and set(reviews) == set(manifest["jobs"]),
            "Incomplete skill review")
    rows = []
    for row in plan["rows"]:
        key = str(row["index"])
        entry = reviews[key]
        # Keep the entire frozen target set. If either skill is inadmissible,
        # use the exact pure condition for both arms at that question.
        new = dict(row)
        for arm, field in zip(NEW_ARMS, ("chat", "response")):
            receipt = vr.read(OUT / arm / "cards" / f"{key}.json")
            require(receipt["request"] == vr.digest(manifest["jobs"][key][field]),
                    "Skill receipt does not match the author input")
            require(entry[arm]["reason"], "Missing per-skill applicability judgment")
            if all(entry[arm]["usable"] for arm in NEW_ARMS):
                card, = receipt["skills"]
                new[arm] = card["title"] + "\n" + card["text"]
                require(vr.digest(new[arm]) == entry[arm]["text_sha"], "Reviewed skill changed")
            else:
                new[arm] = ""
        rows.append(new)
    previous.immutable(OUT / "review.json", reviews)
    previous.immutable(OUT / "plan.json", dict(
        plan, rows=rows, prior_plan=OLD_PLAN, prior_result=OLD_RESULT,
        authors=vr.sha(OUT / "authors.json"), skill_review=vr.sha(OUT / "review.json"),
    ))
    print(vr.sha(OUT / "plan.json"), sum(bool(x[NEW_ARMS[0]]) for x in rows), flush=True)


def requests(plan, arms=ARMS):
    result = solver.jobs(plan, arms)
    if not any(arm in NEW_ARMS for arm in arms):
        return result
    controls = solver.jobs(plan, ("pure",))
    by_id = {r["index"]: r for r in plan["rows"]}
    for key in result:
        i, seed, arm = key.split("-")
        if arm in NEW_ARMS and not by_id[int(i)][arm]:
            result[key] = controls[f"{i}-{seed}-pure"]
    return result


def solve(folder):
    plan = vr.read(OUT / "plan.json")
    original = solver.jobs
    records = requests(plan)
    raw = OUT / "raw"
    raw.mkdir(exist_ok=True)
    for key, body in records.items():
        idx, seed, arm = key.split("-")
        reused = key if arm in solver.ARMS else f"{idx}-{seed}-pure"
        candidate = OLD / "raw" / f"{reused}.json"
        if arm not in solver.ARMS and vr.read(candidate)["request"] != body:
            continue
        require(vr.read(candidate)["request"] == body, "Reused answer request differs")
        dest = raw / f"{key}.json"
        if not dest.exists():
            dest.symlink_to(candidate)
        require(dest.resolve() == candidate, "Reused answer points elsewhere")
    actual = lambda _plan, arms=ARMS: {k: v for k, v in records.items()
                                       if k.rsplit("-", 1)[-1] in arms}
    with patch.multiple(solver, jobs=actual, PORT=18843, URL="http://127.0.0.1:18843"):
        solver.generate(folder, OUT, ARMS, continuous=True)
    require(solver.jobs is original, "Solver job factory was modified")


def score(folder, signature):
    plan = vr.read(OUT / "plan.json")
    grade = vr.read(OUT / "grades.json")
    require(grade["judge_questions"] == vr.sha(OLD / "judge_questions.json")
            == plan["judge_questions"], "Grading reference drift")
    require(vr.sha(OLD / "grades.json") == vr.read(OLD / "result.json")["grades"],
            "Archived control grading changed")
    prior = vr.read(OLD / "grades.json")["marks"]
    old = {k: prior[i]["correct"] for i, k in vr.read(OLD / "mapping.json").items()}
    for blind_id, key in vr.read(OUT / "mapping.json").items():
        i, seed, arm = key.split("-")
        if arm in NEW_ARMS and (OUT / "raw" / f"{key}.json").is_symlink():
            key = f"{i}-{seed}-pure"
        if key in old:
            require(grade["marks"][blind_id]["correct"] == old[key], "Blind control grade mismatch")
    with patch.object(scorer, "jobs", requests):
        scorer.score(folder, OUT, ARMS, signature)
    result = vr.read(OUT / "result.json")
    by = result["by_arm"]
    result["covered"] = [r["index"] for r in plan["rows"] if r[NEW_ARMS[0]]]
    usable = [i for i, r in enumerate(plan["rows"]) if r[NEW_ARMS[0]]]
    result["covered_only"] = dict(
        per_arm=len(usable) * len(plan["seeds"]),
        correct={arm: sum(sum(outcomes[i]) for i in usable) for arm, outcomes in by.items()},
    )
    result["skill_pair"] = scorer.paired(by[NEW_ARMS[0]], by[NEW_ARMS[1]])
    result["skill_vs_rule"] = {a: scorer.paired(by[r], by[a])
                               for a, r in zip(NEW_ARMS, solver.ARMS[1:])}
    vr.atomic(OUT / "result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "production", "expert", "freeze", "solve", "score"))
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--hash")
    parser.add_argument("--credentials", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    solver.check_host()
    if args.stage == "prepare":
        prepare()
        return
    if args.stage == "freeze":
        freeze(args.review)
        return
    writing = args.stage in ("production", "expert")
    path = OUT / ("authors.json" if writing else "plan.json")
    require(vr.sha(path) == args.hash, "Frozen input changed")
    signature = vr.digest([args.stage, args.hash, vr.sha(Path(__file__)),
                           vr.sha(solver.__file__) if not writing else None,
                           vr.sha(OUT / "grades.json") if args.stage == "score" else None])
    if writing:
        root = OUT / ("skill120b" if args.stage == "production" else "skillexpert")
        jobs = vr.read(path)["jobs"]
        action = (partial(production, root=root, jobs=jobs, signature=signature)
                  if args.stage == "production" else partial(expert, root=root, jobs=jobs,
                                                             credentials=args.credentials))
    else:
        root = OUT
        action = solve if args.stage == "solve" else partial(score, signature=args.hash)
    solver.detached(root, args.attempt, signature, action, args.confirm, check_host=solver.check_host)


if __name__ == "__main__":
    main()
