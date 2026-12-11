"""Replay the two cross-problem tree arms against the fixed 33-question solver panel."""

import json
import socket
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

from rule_framework.current_120b_tree import current_catalog
from rule_framework.organization_followup import FamilyScreen
from scripts import run_original_reference_rules as original

vr, require, solver, trial = (
    original.vr,
    original.require,
    original.solver,
    original.trial,
)
old, rag, history = original.old, original.rag, original.HISTORY
ROOT = old.OUT.parent / "solver_published33_1211"
PARENT = "0cfe5a86851d130048c6e4565c9d8ae9baff9b0751c9d8a670dba0d37e2f1f83"
ARMS = original.ARMS
FIELDS = original.prior.FIELDS


def catalog_bank():
    path = current_catalog()
    catalog = vr.read(path)
    bundle_path = (
        history / "full_reference_units/tree_release_20261211/tree_bundle.json"
    )
    require(
        vr.sha(bundle_path)
        == vr.read(path.parents[1] / "latest_120b_tree.json")["bundle_sha256"],
        "Unbound leaf origins",
    )
    origins = {
        leaf["rule_id"]: leaf["sample_ids"] for leaf in vr.read(bundle_path)["rules"]
    }
    panel = vr.read(old.OUT / "plan.json")
    require(vr.sha(old.OUT / "plan.json") == PARENT, "Panel changed")
    guard = FamilyScreen(
        [dict(id=r["id"], question=r["messages"][1]["content"]) for r in panel["rows"]]
    )
    build = vr.read(history.parent / "corrected/source_screen/split.json")["build"]
    excluded = vr.read(
        history / "gold_principle_trial/source_isolation_exclusions.json"
    )
    allowed = {
        r["id"] for r in build if r["id"] not in excluded and not guard.matches(r)
    }
    leaves = []
    for domain in catalog["domains"]:
        for topic in domain["topics"]:
            for leaf in topic["rules"]:
                sources = origins[leaf["rule_id"]]
                if set(sources) <= allowed and sources:
                    leaves.append(
                        dict(
                            id=leaf["rule_id"],
                            sources=sources,
                            text=original.prior.rules([leaf]),
                        )
                    )
    return leaves, allowed


def author_request(source, unit, sid):
    proof = vr.read(source)["evidence"][0]
    raw_path = unit / proof["file"]
    raw = vr.read(raw_path)
    req = raw["request"]
    system, user = req["messages"]
    payload = json.loads(user["content"])
    body = dict(
        model=original.prior.full.author.MODEL,
        instructions=system["content"],
        input=[user],
        reasoning=dict(effort="medium"),
        tools=[],
        max_output_tokens=16384,
        store=False,
        stream=True,
    )
    require(
        vr.sha(raw_path) == proof["sha256"]
        and req["model"] == raw["response"]["model"]
        and req["model"].endswith("/gpt-oss-120b")
        and req["reasoning_effort"] == "medium"
        and req["max_tokens"] == 16384
        and vr.digest(system["content"]) == rag.PROMPT
        and payload["sample_id"] == sid
        and all(any(payload[k]) for k in original.OFFICIAL),
        sid,
    )
    return body, payload


def normalize_expert(response, body, taxonomy):
    require(
        response["status"] == "completed"
        and response["model"] == body["model"]
        and response["reasoning"]["effort"] == "medium",
        "Expert response drift",
    )
    payload = json.loads(body["input"][0]["content"])
    content = "".join(
        p["text"]
        for m in response["output"]
        if m["type"] == "message"
        for p in m["content"]
        if p["type"] == "output_text"
    )
    return original.prior.full.author.extraction.normalize_120b_experience(
        trial.sources.parse_json(content.strip()),
        sample=dict(
            id=payload["sample_id"],
            question=payload["question"],
            prediction="".join(line["text"] for line in payload["prediction_lines"]),
        ),
        taxonomy=taxonomy,
        max_rules_per_sample=payload["max_rules_per_sample"],
        legacy_symbolic=False,
    )


def expert_bank(allowed):
    archive = history / "single_pass_expert_rag"
    batches = {}
    for suffix in ("", "_reserves"):
        batches.update(vr.read(archive / f"historical_request_keys{suffix}.json"))
    reserve = vr.read(archive / "archived_source_reviews_reserves.json")
    archive_file = archive / "archived_source_reviews.json"
    combined = vr.read(archive_file) | reserve
    for pattern in (
        "expert_rag_small_library/reviews/expert/*.json",
        "expert_rag_paired/sources/*.json",
    ):
        for f in history.glob(pattern):
            info = vr.read(f)
            if info.get("traces"):
                traces = info["traces"]
                combined.setdefault(
                    f.stem,
                    dict(first_request=traces[0]["request"], origin=dict(trace=traces)),
                )
    unit = history / "full_reference_units/construction"
    taxonomy = vr.read(unit / "taxonomy.json")
    rows, skipped = [], {}
    read = vr.read
    for sid in sorted(
        (
            set(combined)
            | set(batches)
            | {f.stem for f in (rag.ROOT / "rules").glob("*.json")}
        )
        & allowed
    ):
        source = unit / "experiences" / (sid + ".json")
        if not source.exists():
            skipped[sid] = "Missing full-reference production receipt"
            continue
        body, payload = author_request(source, unit, sid)
        key = vr.digest(body)
        if sid in batches:
            require(batches[sid] == dict(key=key, receipt=vr.sha(source)), sid)
        if (archive / "author_reviews" / (sid + ".json")).exists():
            expected = read(archive / "author_reviews" / (sid + ".json"))[
                "first_response"
            ]
            paths = sorted(
                (archive / "author_api/backup").glob("**/" + key + "/response.json")
            )
            responses = [x.get("response", x) for x in map(read, paths)]
            matches = [x for x in responses if vr.digest(x) == expected]
            if not matches:
                skipped[sid] = (
                    "Archived raw response unavailable for the recorded digest"
                )
                continue
            response = matches[0]
        else:
            if sid in combined:
                item = combined[sid]
                traces = [
                    t
                    for t in item["origin"]["trace"]
                    if t.get("request") == key and t.get("response")
                ]
                if not traces:
                    skipped[sid] = "Different archived author request"
                    continue
                require(len(traces) == 1, sid)
                combined[sid] = dict(item, origin=dict(item["origin"], trace=traces))
            with patch.object(
                vr, "read", lambda p: combined if p == archive_file else read(p)
            ):
                response = original.expert_reply(sid, key)
        require(
            response["model"] == body["model"]
            and response["reasoning"]["effort"] == "medium",
            sid,
        )
        try:
            value = normalize_expert(response, body, taxonomy)
        except (ValueError, KeyError, TypeError) as err:
            skipped[sid] = str(err)[:200]
            continue
        for i, leaf in enumerate(value["experience_rules"]):
            rows.append(
                dict(
                    id=f"{sid}.{i}",
                    sources=[sid],
                    text=original.prior.rules([leaf]),
                    request=key,
                    response=vr.digest(response),
                    official={k: vr.digest(payload[k]) for k in original.OFFICIAL},
                )
            )
    return rows, skipped


def bank():
    leaves, allowed = catalog_bank()
    experts, skipped = expert_bank(allowed)
    old.save(
        ROOT / "eligible_bank.json",
        dict(
            rule120b=leaves,
            treeexpert=experts,
            skipped=skipped,
            catalog=vr.sha(current_catalog()),
        ),
    )


def supplements(folder):
    import os

    author = original.prior.full.author
    unit = history / "full_reference_units/construction"
    taxonomy = vr.read(unit / "taxonomy.json")
    existing = vr.read(ROOT / "eligible_bank.json")
    jobs = {}
    extra_ids = [
        "0ed5315308a29ef4e48e567484354e30bf02ca257c550811e77687a21e7ebcd0",
        "45c6bc18dd7fe8216ea03c78ea01bd68942a3cf69d87338968841d578db48987",
        "bce77e5df846be5c0419ce9f2db47c31c8f4fec271746388d1b25efd9e34c572",
    ]
    _, allowed = catalog_bank()
    for sid in extra_ids:
        require(sid in allowed, "Unscreened extra source")
        body, _ = author_request(unit / "experiences" / (sid + ".json"), unit, sid)
        jobs[sid] = dict(request=body, request_hash=vr.digest(body))
    old.save(ROOT / "supplements_v2.json", jobs)
    pipe = folder / "credentials"
    os.mkfifo(pipe, 0o600)
    try:
        with pipe.open() as stream:
            settings = json.load(stream)
    finally:
        pipe.unlink(missing_ok=True)
    require(
        settings["OPENAI_BASE_URL"].rstrip("/") == author.earlier.URL,
        "Wrong expert endpoint",
    )

    extra = ROOT / "supplemental_experts"
    with patch.object(author, "normalize", normalize_expert):
        for sid, spec in jobs.items():
            author.issue(extra, sid, spec, settings, taxonomy)
    for sid, spec in jobs.items():
        value = vr.read(extra / "rules" / (sid + ".json"))
        (path,) = [
            p
            for p in (extra / "raw" / sid).glob("*.json")
            if vr.sha(p) == value["receipt"]
        ]
        resp = vr.read(path)["response"]
        if value["failure"]:
            existing["skipped"][sid] = dict(
                reason=value["failure"], receipt=value["receipt"]
            )
            continue
        require(
            value["value"] == normalize_expert(resp, spec["request"], taxonomy), sid
        )
        for i, leaf in enumerate(value["value"]["experience_rules"]):
            existing["treeexpert"].append(
                dict(
                    id=f"{sid}.{i}",
                    sources=[sid],
                    text=original.prior.rules([leaf]),
                    request=spec["request_hash"],
                    response=vr.digest(resp),
                    official={
                        k: vr.digest(
                            json.loads(spec["request"]["input"][0]["content"])[k]
                        )
                        for k in original.OFFICIAL
                    },
                )
            )
    old.save(ROOT / "final_bank.json", existing)


def freeze():
    review = vr.read(ROOT / "review.json")
    bank = vr.read(ROOT / "final_bank.json")
    require(
        bank["catalog"] == vr.sha(current_catalog())
        and vr.sha(old.OUT / "plan.json") == PARENT
        and review["bank"] == vr.sha(ROOT / "final_bank.json"),
        "Unbound sources",
    )
    parent = vr.read(old.OUT / "plan.json")
    panels = {arm: {r["id"]: r for r in bank[arm]} for arm in ARMS}
    rows = []
    for source, item in zip(parent["rows"], review["rows"], strict=True):
        require(source["index"] == item["index"], "Review order")
        row = {k: source[k] for k in ("index", "id", "messages")}
        for arm in ARMS:
            chosen = panels[arm][item[arm]["id"]]
            require(
                item[arm]["scope"]
                and chosen["sources"] == item[arm]["sources"]
                and not set(chosen["sources"]) & set(review["excluded_examples"]),
                "Missing or mismatched source review",
            )
            row[arm] = chosen["text"]
        rows.append(row)
    plan = dict(
        rows=rows,
        shards={"0": [r["index"] for r in rows]},
        prior=PARENT,
        review=vr.sha(ROOT / "review.json"),
        **{k: parent[k] for k in ("judge", "rubric", "seeds")},
    )
    require(len(old.jobs(plan, ARMS)) == 198, "Incomplete treatments")
    old.save(ROOT / "plan.json", plan)


def main():
    global ROOT
    stage, attempt, mode = sys.argv[1:4]
    if socket.gethostname().split(".")[0] == "node13":
        require(
            stage == "shard0", "Only frozen solver requests are delegated to node13"
        )
        rag.configure_node()
        ROOT = rag.ROOT.parent / ROOT.name
    solver.check_host()
    path = {
        "bank": old.OUT / "plan.json",
        "freeze": ROOT / "review.json",
        "extra": ROOT / "eligible_bank.json",
    }.get(stage, ROOT / "plan.json")
    if stage in ("shard0", "collect", "score"):
        require(
            vr.sha(path)
            == "00c4d960e19b289f9b6c95a27c92237238851587ecea3f57e35e2438c85a9b8b",
            "Unregistered solver plan",
        )
    signature = vr.digest(
        [
            stage,
            vr.sha(path),
            vr.sha(Path(__file__)),
            sys.argv[4:],
            vr.sha(ROOT / "grades.json") if stage == "score" else None,
        ]
    )
    directory = ROOT / stage

    def run(folder):
        if stage == "bank":
            bank()
        elif stage == "extra":
            supplements(folder)
        elif stage == "freeze":
            freeze()
        elif stage == "score":
            with patch.multiple(rag, ROOT=ROOT, ARMS=ARMS):
                rag.score(vr.read(path))
        else:
            plan = vr.read(path)
            with (
                patch.multiple(trial, OUT=ROOT, ARMS=ARMS),
                patch.object(solver, "jobs", old.jobs),
            ):
                if stage == "shard0":
                    gpu = int(sys.argv[4])
                    with patch.object(
                        solver, "service", partial(solver.service, gpu_indices=[gpu])
                    ):
                        trial.solve(folder, directory, plan, 0, gpu)
                elif stage == "collect":
                    trial.collect(plan)
                else:
                    raise ValueError(stage)

    require(mode in ("run", "confirm"), "Wrong launch mode")
    solver.detached(
        directory,
        int(attempt),
        signature,
        run,
        mode == "confirm",
        check_host=solver.check_host,
    )


if __name__ == "__main__":
    main()
