"""Rebuild the original majority + attribution baseline from read-only local archives."""
from scripts import recheck_claims33 as review

old = review.original
read, digest, sha, require = old.read, old.digest, old.sha, old.require


def _replay_votes(rows, panel, claims, expected):
    """Reparse all three first answers, including the original content failures and tie."""
    from scripts.run_gpt_oss_selfcheck import parse_json

    run = old.run
    config = read(run.ROOT / "freeze.json")["model"]
    ballots = {view: {} for view in old.policy.VIEWS}
    for key, view, _, msg, h, validate in run.tasks(rows, panel, claims):
        folder = run.ROOT / "judgments" / h
        receipt = read(folder / "result.json")
        files = {path.split("/")[-1]: v for path, v in receipt["files"].items()}
        require(set(files) == {"request.json", "response.json", "raw.json"}
                and all(sha(folder / f) == v for f, v in files.items()), "Changed ballot evidence")
        logged, response, raw = (read(folder / f) for f in ("request.json", "response.json", "raw.json"))
        cfg = dict(config, api_base=read(folder / "endpoint.json"))
        req = logged["request"]
        require(cfg["api_base"] in run.model.URLS and receipt["resampled"] is False
                and receipt["binding"] == digest([msg, cfg["max_tokens"], digest(cfg)])
                and receipt["input_sha256"] == digest(msg) and receipt["configuration_sha256"] == digest(cfg)
                and req["messages"] == msg and digest(req) == logged["request_sha256"] and not req.get("tools")
                and all(req[f] == cfg[f] for f in ("model", "temperature", "top_p", "reasoning_effort", "max_tokens"))
                and raw["model"] == cfg["model"] and response["raw_sse_sha256"] == files["raw.json"]
                and digest(raw["prompt_token_ids"]) == receipt["effective_input"]["sha256"]
                and response["http_status"] == 200 and not response.get("error"), "Changed ballot input")
        try:
            value = validate(parse_json(response["content"]))
        except (ValueError, KeyError, TypeError) as exc:
            require(receipt["status"] == "content_failure" and receipt["value"] is None
                    and receipt["reason"] == f"{type(exc).__name__}: {exc}", "Changed ballot failure")
            value = old.base.fallback(receipt["reason"])
        else:
            require(receipt["status"] == "complete" and receipt["value"] == value, "Changed ballot decision")
        ballots[view][key] = value
    ballots["vote"] = {k: old.policy.votes(rows[spec["i"] - 1], {v: ballots[v][k] for v in old.policy.VIEWS})
                       for k, spec in panel["jobs"].items()}
    require(ballots == read(run.ROOT / "answers.json") and digest(ballots) == expected
            and read(run.ROOT / "readout.json") == dict(freeze=old.strict.MAIN, answers=expected),
            "Ballots or majority votes changed")
    fixed, ties = old.scoring.adjudicate(ballots)
    require(len(ties) == 1, "Changed upstream failure")
    return fixed["vote"]


def load():
    """Local preparation only. No reference decisions are needed to select any pairing."""
    from scripts.judge33_review import cached_checks

    root = old.run.ROOT
    require(sha(root / "freeze.json") == old.strict.MAIN, "Different three-view study")
    rows, panel, claims = old.run.verify(root)
    groups = panel["groups"]
    require(len(rows) == 33 and sum(len(row["roots"]) for row in rows) == 127
            and len(panel["jobs"]) == 297 and len(groups) == 264 and sum(len(g["keys"]) for g in groups) == 327
            and {k for g in groups for k in g["keys"]} == panel["jobs"].keys(), "Different publication panel")

    source = read("experiments/claims33/attribution.json")
    archive = source["comparison"]
    plan = read(old.ROOT / "freeze.json")
    original = plan["panels"]["main"]
    require(archive["freeze"] == sha(old.ROOT / "freeze.json") and plan["parents"][0] == old.strict.MAIN
            and plan["questions"] == digest(source["questions"])
            and plan["model"]["instruction"] == old.PROMPT, "Different attribution protocol")
    vote = _replay_votes(rows, panel, claims, original["input"])
    mapping, tasks = old.targeted(rows, panel, vote, source["questions"])
    require(digest(mapping) == original["mapping"] and sorted(tasks) == original["requests"]
            and sum(bool(v) for v in mapping.values()) == 234
            and sum(map(len, mapping.values())) == len(tasks) == 288, "Different majority nominations")
    # Only the 288 original main requests. No probes or later all-root expansion.
    checked = cached_checks({h: task[3] for h, task in tasks.items()})
    prior = old.resolve(rows, panel, vote, mapping, checked)
    baseline = archive["reports"]["main"]
    require(prior == read(old.ROOT / "main.json") and digest(prior) == baseline["answers"]
            and digest(read(old.ROOT / "values.json")) == archive["raw"]
            and digest(old.base.grade(rows, panel, prior)) == baseline["grade"]
            and sum(v["location_status"] == "content_failure" for v in prior.values()) == 1,
            "Original decisions or publication order did not replay")
    scores = baseline["comparisons"]["judge1"]["scores"]
    require(scores["strict"] == 220 and scores["total"] == 297 and scores["rate"] == 220 / 297,
            "Different historical baseline")

    reports = {k: {rid: checked[h] for rid, h in links.items()} for k, links in mapping.items()}
    nearby = {}
    for k, links in mapping.items():
        sid = rows[panel["jobs"][k]["i"] - 1]["id"]
        nearby[k] = {rid: claims[sid][rid]["nearby"] for rid in links}
    evidence = dict(three_views=old.strict.MAIN, ballots=original["input"], vote=digest(vote),
                    attribution=archive["freeze"], nominations=original["mapping"], prior=digest(prior),
                    claims=digest(claims), nearby=digest(nearby), reports=digest(reports),
                    publications=digest(groups), grade=baseline["grade"])
    return rows, panel, vote, prior, reports, nearby, evidence


def messages(rows, panel, reports, nearby, k, rid, stage):
    require(stage in ("first", "main", "control") and rid in reports[k] and rid in nearby[k],
            "Unknown review stage or unproposed root")
    job = panel["jobs"][k]
    row = rows[job["i"] - 1]
    root, = (r for r in row["roots"] if r["root_id"] == rid)
    return review.messages(job["diagnosis"], root, nearby=None if stage == "first" else nearby[k][rid],
                           earlier_summary=reports[k][rid]["ground"] if stage == "main" else None)
