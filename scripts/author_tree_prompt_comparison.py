"""Replay the archived tree-construction prompts with the expert author."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import time

import httpx
from dotenv import dotenv_values

from scripts import author_skill_supplements as earlier
from scripts import generate_experience_rules as extraction
from scripts import run_experience_first_120b as legacy
from scripts import run_solver_transfer as solver
from scripts.response_stream import read_response_stream
from scripts.run_corrected_pipeline import immutable
from scripts.timed_retrieval_runtime import detached, require, vr

ROOT = solver.host.HOT / "results"
STUDY = ROOT / "solver_tree_prompt_20261208"
HISTORICAL = ROOT / "qwen30b_step_verifier"
CONSTRUCTION = HISTORICAL / "corrected/construction"
MODEL = earlier.MODEL
VERSION = "tree-extract-20261110"
PROMPT_SHA = "d62ddd83d62ecf1474ceddea68d8054b7b2ab5d35b35ca6078ff76aec98aefc8"


def prepare(batch, targets):
    catalog = vr.read(HISTORICAL / "aligned_old99/final_revision_balanced/catalog.json")
    bundle = vr.read(HISTORICAL / "corrected/pipeline/tree_bundle.json")
    old_plan = vr.read(ROOT / "solver_transfer_1207_hard/plan.json")
    require(
        vr.sha(ROOT / "solver_transfer_1207_hard/plan.json")
        == "d8d0214cd6940c5f72bf6ae3a31e61393818eea492e1cc840a6fbdb4ed0872ce",
        "Historical solver cohort changed",
    )
    if batch == "hard17":
        require(targets is None, "Use the original frozen hard cohort")
        rows = [{k: row[k] for k in ("index", "id", "leaf", "relation")}
                for row in old_plan["rows"]]
    else:
        require(targets is not None, "Missing frozen expansion selections")
        rows = vr.read(targets)
        screen = HISTORICAL / "corrected/source_screen"
        reserve = vr.read(screen / "split.json")["reserve"]
        for row in rows:
            sid = row["id"]
            label = HISTORICAL / "corrected/final_labels/labels" / f"{sid}.json"
            require(row["index"] in old_plan["candidates"]
                    and reserve[row["index"]]["id"] == sid
                    and vr.read(label)["judgment"]["verdict"] == "incorrect",
                    "Expansion target escaped the screened historical wrong pool")
    require(rows and len({row["id"] for row in rows}) == len(rows), "Invalid targets")
    leaves = {
        rule["rule_id"]: rule for domain in catalog["domains"]
        for topic in domain["topics"] for rule in topic["rules"]
    }
    jobs = {}
    prompts = set()
    for row in rows:
        rid = row["leaf"]
        row["tree_fields"] = {k: leaves[rid][k] for k in ("title", "trigger", "check_logic")}
        row["sources"] = sorted({e["sample_id"] for e in bundle["provenance"][rid]})
        for sid in row["sources"]:
            if sid in jobs:
                continue
            evidence = vr.read(CONSTRUCTION / "experiences" / f"{sid}.json")["evidence"]
            original = CONSTRUCTION / evidence[0]["file"]
            require(vr.sha(original) == evidence[0]["sha256"]
                    and original.parts[-3] == "extract_experience", "Bad first-review evidence")
            saved = vr.read(original)
            req = saved["request"]
            system, user = req["messages"]
            fields = json.loads(user["content"])
            require(system["role"] == "system" and user["role"] == "user"
                    and fields["sample_id"] == sid and saved["status"] == "received"
                    and req["model"] == saved["response"]["model"]
                    and req["model"].endswith("/gpt-oss-120b")
                    and req["max_tokens"] == 16384 and req["reasoning_effort"] == "medium",
                    "Historical request drift")
            prompts.add(sha256(system["content"].encode()).hexdigest())
            body = dict(model=MODEL, instructions=system["content"], input=[user],
                        reasoning={"effort": req["reasoning_effort"]}, tools=[],
                        max_output_tokens=req["max_tokens"], store=False, stream=True)
            require([dict(role="system", content=body["instructions"]), *body["input"]]
                    == req["messages"], "Author messages changed")
            jobs[sid] = dict(tree_receipt=evidence[0], extra_tree_turns=evidence[1:],
                             request=body, request_hash=vr.digest(body))
    require(prompts == {PROMPT_SHA}, "Mixed or unexpected historical system prompt")
    out = STUDY / batch
    immutable(out / "freeze.json", dict(version=VERSION, jobs=jobs, rows=rows,
              prompt_sha256=PROMPT_SHA, taxonomy=bundle["taxonomy"]))
    print(f"{len(rows)} targets, {len(jobs)} author requests", flush=True)


def normalize(response, body, taxonomy):
    require(response["status"] == "completed", "Incomplete author response")
    content = "".join(p["text"] for m in response["output"]
                      if m["type"] == "message" for p in m["content"]
                      if p["type"] == "output_text").strip()
    if content.startswith("```json\n") and content.endswith("```"):
        content = content[8:-3].strip()
    escaped, _ = legacy.escape_json_controls(content)
    parsed, _, _ = legacy.b.parse_json_escapes(escaped, repair=True)
    fields = json.loads(body["input"][0]["content"])
    sample = dict(id=fields["sample_id"], question=fields["question"],
                  prediction="".join(line["text"] for line in fields["prediction_lines"]))
    return extraction.normalize_120b_experience(
        parsed, sample=sample, taxonomy=taxonomy,
        max_rules_per_sample=fields["max_rules_per_sample"],
    )


def issue(out, sid, spec, settings, taxonomy):
    body = spec["request"]
    folder = out / "raw" / sid
    require(vr.digest(body) == spec["request_hash"], "Author request drift")
    immutable(folder / "request.json", body)
    result_path = out / "rules" / f"{sid}.json"
    if result_path.exists():
        require(vr.read(result_path)["request_hash"] == spec["request_hash"], "Invalid checkpoint")
        return
    for slot, retry in (("OPENAI_API_KEY", 0), ("BACKUP", 0), ("BACKUP", 1)):
        if not settings.get(slot):
            continue
        if retry:
            previous = folder / f"{slot}.json"
            if not previous.exists() or vr.read(previous).get("http_status") not in (502, 503, 504):
                continue
        suffix = "-retry1" if retry else ""
        path = folder / f"{slot}{suffix}.json"
        if not path.exists():
            if retry:
                time.sleep(8)
            rec = dict(request_hash=spec["request_hash"], started=time.time())
            vr.atomic(path, rec)
            with httpx.Client(headers={"Authorization": "Bearer " + settings[slot]},
                              follow_redirects=False) as client:
                try:
                    with client.stream("POST", earlier.URL + "/responses", json=body,
                                       timeout=1200) as response:
                        read_response_stream(response, rec, path, started=time.monotonic(),
                                             timeout=1200, save=vr.atomic)
                except httpx.HTTPStatusError:
                    pass
        rec = vr.read(path)
        require(rec["request_hash"] == spec["request_hash"], "Author response drift")
        response = rec.get("response") or {}
        error = (response.get("error") or {}).get("code")
        if rec.get("http_status") in (502, 503, 504) and not retry:
            continue
        if rec.get("http_status") in (401, 402, 403, 429) or error in {
                "pre_consume_token_quota_failed", "rate_limit_exceeded", "insufficient_quota"}:
            continue
        require(response.get("model") == MODEL
                and (response.get("reasoning") or {}).get("effort") == "medium"
                and response.get("status") in ("completed", "incomplete"),
                f"{sid}: unresolved response (HTTP {rec.get('http_status')})")
        value, failure = None, None
        try:
            value = normalize(response, body, taxonomy)
        except (KeyError, ValueError, TypeError) as exc:
            failure = str(exc)
        immutable(result_path, dict(request_hash=spec["request_hash"], receipt=vr.sha(path),
                                    failure=failure, value=value))
        return
    raise ValueError(f"{sid}: no authorized API credential completed the request")


def author(out, credentials, _folder):
    freeze = vr.read(out / "freeze.json")
    settings = dotenv_values(credentials, interpolate=False)
    require((settings.get("OPENAI_BASE_URL") or "").rstrip("/") == earlier.URL,
            "Unexpected author endpoint")
    run = partial(issue, out, settings=settings, taxonomy=freeze["taxonomy"])
    jobs = list(freeze["jobs"].items())
    reused = []
    if out.name == "expansion":
        parent = STUDY / "hard17"
        prior = vr.read(parent / "freeze.json")["jobs"]
        for sid, spec in jobs:
            if sid in prior:
                require(prior[sid] == spec, "Prior author input differs")
                reused.append(sid)
        jobs = [(sid, spec) for sid, spec in jobs if sid not in reused]
    # One live request validates the authorized endpoint before parallel submission.
    if jobs:
        run(*jobs[0])
        failures = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = {pool.submit(run, *job): job[0] for job in jobs[1:]}
            for future in as_completed(pending):
                try:
                    future.result()
                except Exception as exc:
                    failures.append(pending[future])
                    print(pending[future], type(exc).__name__, str(exc), flush=True)
        require(not failures, f"{len(failures)} author jobs incomplete")
    for sid in reused:
        prior_file = parent / "rules" / f"{sid}.json"
        for _ in range(240):
            if prior_file.exists():
                break
            time.sleep(5)
        require(prior_file.exists(), f"{sid}: original author task is unfinished")
        prior_rule = vr.read(prior_file)
        require(prior_rule["request_hash"] == freeze["jobs"][sid]["request_hash"],
                "Prior author receipt differs")
        immutable(out / "rules" / f"{sid}.json",
                  dict(prior_rule, reused_receipt=vr.sha(prior_file)))
    immutable(out / "complete.json", {
        sid: vr.sha(out / "rules" / f"{sid}.json") for sid in freeze["jobs"]
    })


def verify(out):
    freeze = vr.read(out / "freeze.json")
    complete = vr.read(out / "complete.json")
    require(set(complete) == set(freeze["jobs"]), "Author jobs incomplete")
    records = {}
    for sid, spec in freeze["jobs"].items():
        body = spec["request"]
        original = CONSTRUCTION / spec["tree_receipt"]["file"]
        require(vr.sha(original) == spec["tree_receipt"]["sha256"]
                and vr.digest(body) == spec["request_hash"]
                and sha256(body["instructions"].encode()).hexdigest() == PROMPT_SHA,
                "Author provenance changed")
        require([dict(role="system", content=body["instructions"]), *body["input"]]
                == vr.read(original)["request"]["messages"], "Author messages changed")
        result_path = out / "rules" / f"{sid}.json"
        require(vr.sha(result_path) == complete[sid], "Author result changed")
        saved = vr.read(result_path)
        raw_root = STUDY / "hard17" if "reused_receipt" in saved else out
        if raw_root != out:
            require(vr.sha(raw_root / "rules" / f"{sid}.json") == saved["reused_receipt"],
                    "Reused rule changed")
        raw, = [f for f in (raw_root / "raw" / sid).glob("*.json")
                if vr.sha(f) == saved["receipt"]]
        receipt = vr.read(raw)
        response = receipt["response"]
        require(receipt["request_hash"] == spec["request_hash"] == saved["request_hash"]
                and vr.read(raw.parent / "request.json") == body
                and response.get("model") == MODEL
                and (response.get("reasoning") or {}).get("effort") == "medium",
                "Author receipt does not match the frozen request")
        try:
            canonical = normalize(response, body, freeze["taxonomy"])
        except (KeyError, ValueError, TypeError) as exc:
            records[sid] = dict(failure=str(exc), rules=0)
        else:
            if canonical != saved["value"]:
                immutable(out / "normalized" / f"{sid}.json",
                          dict(value=canonical, receipt=saved["receipt"]))
            records[sid] = dict(rules=len(canonical["experience_rules"]))
    report = dict(batch=out.name, version=VERSION, model=MODEL, prompt_sha256=PROMPT_SHA,
                  freeze=vr.sha(out / "freeze.json"), complete=vr.sha(out / "complete.json"),
                  targets=len(freeze["rows"]), sources=records)
    immutable(out / "verified.json", report)
    print(out.name, len(records), sum(r["rules"] for r in records.values()),
          sum("failure" in r for r in records.values()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "author", "confirm", "verify"))
    parser.add_argument("batch", choices=("hard17", "expansion"))
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--credentials", type=Path)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action in ("prepare", "verify"):
        solver.check_host()
        if args.action == "prepare":
            prepare(args.batch, args.targets)
        else:
            verify(STUDY / args.batch)
    else:
        out = STUDY / args.batch
        detached(out, args.attempt, vr.sha(out / "freeze.json"),
                 partial(author, out, args.credentials), args.action == "confirm",
                 check_host=solver.check_host)


if __name__ == "__main__":
    main()
