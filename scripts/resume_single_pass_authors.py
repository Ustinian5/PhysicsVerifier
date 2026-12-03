"""Resume the interrupted source-only Astra study with its original requests and traceable credentials."""
import argparse
from collections import Counter
from pathlib import Path
import socket

from scripts import complete_single_pass_reviews as batch
from scripts import run_gpt_oss_selfcheck as decoder

author = batch.author
read, sha, digest, require, freeze = batch.read, batch.sha, batch.digest, batch.require, batch.freeze
OUT = batch.RUN / "after_recharge"
PARTIAL = batch.RUN / "partial_labels.json"


def prepare():
    ledger = read(batch.RUN / "partial_verification.json")
    original = read(batch.RUN / "plan.json")
    require(sha(PARTIAL) == ledger["label_file"] and ledger["source_plan"] == sha(batch.RUN / "plan.json")
            and sha(batch.INPUTS / "manifest.json") == original["inputs"], "Changed frozen source ledger")
    labels = read(PARTIAL)
    require(set(labels["pending"]).isdisjoint(labels["reviewed"]) and
            len(labels["pending"]) + len(labels["reviewed"]) == ledger["registered"], "Unaccounted source")
    freeze(OUT / "plan.json", dict(partial=sha(PARTIAL), original=sha(batch.RUN / "plan.json"),
           registered=ledger["registered"], completed=len(labels["reviewed"]), todo=labels["pending"],
           code={p.name:sha(p) for p in (Path(__file__), Path(batch.__file__), Path(author.__file__))}))


def cached_response(body):
    key = digest(body)
    old = batch.ROOT / "author_api" / "backup"
    paths = [old / key, *sorted((old / "retries").glob("*/" + key)),
             *sorted(OUT.glob("attempt_*/api/" + key)), *sorted(OUT.glob("attempt_*/api/retries/*/" + key))]
    found = []
    for path in paths:
        if not (path / "transport.json").exists():
            continue
        journal = read(path / "transport.json")
        require(journal["request"] == key and read(path / "request.json") == body, "Historical request mismatch")
        if (path / "response.json").exists():
            value = read(path / "response.json")
            wire = journal.get("response")
            if wire is None:
                wire = read(path / "retrieval.json")["response"]
            require(wire == value and value["model"] == author.EXPERT and value["reasoning"]["effort"] == "medium",
                    "Wire response mismatch")
            found.append((value, path))
        elif journal.get("response"):
            freeze(path / "response.json", journal["response"])
            return cached_response(body)
        elif journal.get("http_status") == 200:
            receipt = read(path / "retrieval.json")
            require(receipt["response_id"] == journal.get("stream_response_id") and
                    receipt["stream_sha256"] == sha(path / journal["stream_events"]) and
                    receipt["http_status"] in (404, 405, 410) and not body["store"], "Unreconciled stream")
        else:
            require(journal.get("http_status") in (401, 403, 429) and not journal.get("stream_response_id"),
                    "Unresolved previous POST")
    require(len(found) <= 1, "Duplicate historical response")
    return found[0] if found else (None, None)


def get(body, folder, client, url):
    value, location = cached_response(body)
    if value is None:
        require(client is not None, "Response missing during offline replay")
        batch.request(folder / "api", body, client, url)
        value, location = cached_response(body)
    require(value and value["status"] == "completed", "Historical response did not complete")
    return value, location


def source(sid, initial, folder, client=None, url=None):
    import json
    manifest = read(batch.INPUTS / "manifest.json")
    path = batch.INPUTS / (sid + ".json")
    packet = read(path)
    body = read(batch.KEYS / (sid + ".json"))
    require(sha(path) == manifest["jobs"][sid] and packet["body"] == body and
            digest(body) == packet["key"] == initial["first_request"], "Source-only first request changed")
    evidence = json.loads(body["input"][0]["content"])
    require(sid == evidence["sample_id"] and body["model"] == author.EXPERT and not body["tools"]
            and not batch.re.search(manifest["screen"], body["input"][0]["content"], batch.re.I),
            "Ineligible source")
    first, p1 = get(body, folder, client, url)
    if initial["completed_first"]:
        require(initial["first_response"] == digest(first), "Previously completed first review changed")
    draft = author.final_text(first)
    require(not batch.re.search(manifest["screen"], draft, batch.re.I), "Ineligible first review")
    qa = batch.qa_request(body, draft)
    second, p2 = get(qa, folder, client, url)
    repairs = []
    try:
        review = batch.reviewed_value(second, len(evidence["prediction_lines"]), manifest["screen"])
    except json.JSONDecodeError:
        raw = author.final_text(second).strip().removeprefix("```json").removesuffix("```").strip()
        obj = decoder.parse_json(raw)
        repairs = list(decoder.LAST_JSON_REPAIRS)
        require(repairs == [dict(type="escape_illegal_literal_backslash")], "Ambiguous JSON correction")
        checked = dict(second, output=[dict(type="message", role="assistant", content=[dict(text=json.dumps(obj))])])
        review = batch.reviewed_value(checked, len(evidence["prediction_lines"]), manifest["screen"])
    require(review["status"] in ("error_found", "no_error_found", "uncertain", "source_discrepancy"),
            "Invalid historical assessment")
    published = dict(source=sid, model=author.EXPERT, first_request=digest(body), first_response=digest(first),
                     first_status=first["status"], archived=False, author_route="astra_api",
                     qa_request=digest(qa), qa_response=digest(second), qa_status=second["status"], review=review)
    if repairs:
        published["repairs"] = repairs
    freeze(batch.ROOT / "author_reviews" / (sid + ".json"), published)
    freeze(OUT / "sources" / (sid + ".json"), dict(first=str(p1), qa=str(p2), first_request=digest(body),
           qa_request=digest(qa), first_response=digest(first), qa_response=digest(second),
           record=sha(batch.ROOT / "author_reviews" / (sid + ".json")), repairs=repairs))
    return dict(source=sid, status=review["status"], provenance="recharged_astra_api",
                first_request=digest(body), qa_response=digest(second), review=review)


def finish(plan, folder, client=None, url=None):
    labels = dict(read(PARTIAL)["reviewed"])
    for sid, initial in plan["todo"].items():
        labels[sid] = source(sid, initial, folder, client, url)
        print("Reconciled source", sid[:10], flush=True)
    freeze(OUT / "labels.json", dict(authors=author.EXPERT, reviewed=labels, pending={}))
    require(len(labels) == plan["registered"], "Incomplete source coverage")
    if client is None:
        calls = sorted(OUT.glob("attempt_*/api/**/response.json"))
        freeze(OUT / "verification.json", dict(model=author.EXPERT, node=socket.gethostname(),
               code=plan["code"], registered=len(labels), previously_completed=plan["completed"],
               reused_first=sum(x["completed_first"] for x in plan["todo"].values()), new_responses=len(calls),
               outcomes=dict(Counter(x["status"] for x in labels.values())), labels=sha(OUT / "labels.json"),
               original_partial=sha(PARTIAL), replayed_from_wire=True))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "run", "confirm", "verify"))
    cli.add_argument("--attempt", type=int, default=1)
    cli.add_argument("--credential", choices=("primary", "backup"), default="primary")
    cli.add_argument("--env-file", type=Path)
    args = cli.parse_args()
    require(socket.gethostname().split(".")[0] == "node14", "Use the original source archive")
    prepare()
    if args.action == "prepare":
        return
    plan = read(OUT / "plan.json")
    folder = OUT / f"attempt_{args.attempt}"
    if args.action == "verify":
        finish(plan, folder)
    elif args.action == "confirm":
        author.final.confirm(folder, sha(OUT / "plan.json"))
    else:
        require(args.env_file is not None and args.attempt > 0, "Missing credential delivery path")
        with author.final.base.r.run_lock(batch.ROOT / "author.lock"):
            freeze(folder / "route.json", dict(credential=args.credential, node="node14", plan=sha(OUT / "plan.json")))
            author.final.base.runtime.wait_detached(folder, sha(OUT / "plan.json"))
            url, client = batch.connection(args.env_file, args.credential)
            with client:
                finish(plan, folder, client, url)


if __name__ == "__main__":
    main()
