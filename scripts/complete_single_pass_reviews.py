"""Finish only missing historical Astra reviews using a project credential selected at restart."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import re
import socket
import stat
from urllib.parse import urlsplit
from urllib.parse import quote

import httpx
from dotenv import dotenv_values

from scripts import author_single_pass_rag as author

ROOT = author.MASTER
BATCH = "remaining_sources"
RUN = ROOT / "author_runs" / BATCH
INPUTS = ROOT / "author_inputs" / BATCH
KEYS = ROOT / "historical_inputs"
read, sha, digest, require, freeze = author.read, author.sha, author.digest, author.require, author.freeze


def prepare():
    from scripts import run_single_pass_expert_rag as study

    original = read(ROOT / "plan.json")
    for stem in ("historical_request_keys", "archived_source_reviews"):
        for suffix in ("", "_reserves"):
            path = ROOT / f"{stem}{suffix}.json"
            require(original["files"][str(path)] == sha(path), "Historical registry changed")
    keys = study.combined("historical_request_keys")
    archived = study.combined("archived_source_reviews")
    remaining = sorted(set(keys) - set(archived))
    freeze(RUN / "sources.json", remaining)
    author.prepare(RUN / "sources.json", BATCH)
    inputs = read(INPUTS / "manifest.json")
    for sid in remaining:
        packet = read(INPUTS / f"{sid}.json")
        require(packet["body"] == read(KEYS / f"{sid}.json") and
                packet["key"] == keys[sid]["key"] == digest(packet["body"]), "Changed source-only request")
        require(not re.search(inputs["screen"], packet["body"]["input"][0]["content"], re.I),
                "Source outside the approved scope")
    freeze(RUN / "plan.json", dict(historical_sources=len(keys), archived=sorted(archived),
           pending=remaining, inputs=sha(INPUTS / "manifest.json"), model=author.EXPERT,
           runner=sha(Path(__file__)), original_transport=sha(Path(author.__file__))))


def connection(path, slot):
    pipe = stat.S_ISFIFO(path.stat().st_mode)
    with path.open() as stream:
        settings = dotenv_values(stream=stream, interpolate=False)
    if pipe:
        path.unlink()
    token = settings.get("BACKUP" if slot == "backup" else "OPENAI_API_KEY")
    base = (settings.get("OPENAI_BASE_URL") or "").rstrip("/")
    url = urlsplit(base)
    require(url.scheme == "https" and url.netloc == "yeysai.com" and url.path == "/v1"
            and not (url.query or url.fragment) and token and not any(c.isspace() for c in token),
            "Invalid project endpoint or missing selected credential")
    return base + "/responses", httpx.Client(headers={"Authorization": "Bearer " + token}, follow_redirects=False)


def qa_request(body, draft):
    evidence = json.loads(body["input"][0]["content"])
    source = dict(historical_input=evidence, historical_first_review=draft)
    return dict(body, instructions=author.QA + " Return only the JSON object. Give a line range for each confirmed error.",
                input=[dict(role="user", content=json.dumps(source, ensure_ascii=False))])


def reviewed_value(response, lines, screen):
    text = author.final_text(response).strip().removeprefix("```json").removesuffix("```").strip()
    require(not re.search(screen, text, re.I), "Ineligible reviewed source")
    obj = json.loads(text)
    fields = ("status", "summary", "key_errors", "uncertain")
    require(isinstance(obj, dict) and all(k in obj for k in fields), "Missing review fields")
    require(isinstance(obj["key_errors"], list), "Invalid error list")
    for item in obj["key_errors"]:
        require(1 <= item["line_start"] <= item["line_end"] <= lines and item["message"].strip()
                and item["correction"].strip(), "Invalid historical source citation")
    return {k: obj[k] for k in fields}


def recover_stream(folder, body, client, url):
    """Try the original response ID before opening a new attempt for a truncated stream."""
    journal = read(folder / "transport.json")
    require(journal.get("http_status") == 200 and journal.get("request") == digest(body) and
            not journal.get("response") and not journal.get("stream_error") and
            journal.get("stream_response_id"), "Unclassified provider failure")
    receipt = folder / "retrieval.json"
    if not receipt.exists():
        identifier = journal["stream_response_id"]
        fetched = client.get(url + "/" + quote(identifier, safe=""), timeout=60)
        record = dict(response_id=identifier, http_status=fetched.status_code,
                      stream_sha256=sha(folder / journal["stream_events"]))
        if fetched.is_success:
            obj = fetched.json()
            require(obj.get("id") == identifier and obj.get("model") == author.EXPERT and
                    obj.get("reasoning", {}).get("effort") == "medium" and
                    obj.get("status") in ("completed", "incomplete"), "Original response is still unresolved")
            record["response"] = obj
        else:
            require(not body["store"] and fetched.status_code in (404, 405, 410),
                    "Unable to reconcile original response: HTTP " + str(fetched.status_code))
        freeze(receipt, record)
    record = read(receipt)
    require(record["stream_sha256"] == sha(folder / journal["stream_events"]) and
            record["response_id"] == journal["stream_response_id"], "Interrupted stream changed")
    if "response" in record:
        freeze(folder / "response.json", record["response"])
        return record["response"]


def request(store, body, client, url):
    key = digest(body)
    for attempt in range(3):
        path = store if attempt == 0 else store / "retries" / str(attempt)
        folder = path / key
        if (folder / "response.json").exists() or not (folder / "transport.json").exists():
            try:
                return author.call(path, body, client, url)
            except RuntimeError as exc:
                if str(exc) != "stream ended without terminal response; no automatic retry":
                    raise
        elif read(folder / "transport.json").get("response"):
            return author.call(path, body, client, url)
        recovered = recover_stream(folder, body, client, url)
        if recovered is not None:
            return recovered
    raise RuntimeError("Three truncated streams for the same historical request")


def process(sid, manifest, store, url, client):
    path = INPUTS / f"{sid}.json"
    require(sha(path) == manifest["jobs"][sid], "Changed historical source")
    item = read(path)
    body = item["body"]
    evidence = json.loads(body["input"][0]["content"])
    require(item["key"] == digest(body) and evidence["sample_id"] == sid, "Wrong historical author input")
    dest = ROOT / "author_reviews" / f"{sid}.json"
    if dest.exists():
        require(read(dest)["first_request"] == item["key"], "Prior review used a different source")
        return
    archived = item.get("first_archived")
    first = archived["raw"] if archived else request(store, body, client, url)
    require(first["model"] == author.EXPERT and first["reasoning"]["effort"] == "medium", "Wrong author")
    result = dict(source=sid, model=author.EXPERT, first_request=item["key"], first_response=digest(first),
                  first_status=first["status"], archived=bool(archived), author_route="astra_api")
    if first["status"] == "completed":
        draft = author.final_text(first)
        require(not re.search(manifest["screen"], draft, re.I), "Ineligible historical draft")
        qa_body = qa_request(body, draft)
        checked = request(store, qa_body, client, url)
        result.update(qa_request=digest(qa_body), qa_response=digest(checked), qa_status=checked["status"])
        if checked["status"] == "completed":
            try:
                result["review"] = reviewed_value(checked, len(evidence["prediction_lines"]), manifest["screen"])
            except (KeyError, TypeError, ValueError) as exc:
                result["format_failure"] = str(exc)
    freeze(dest, result)


def complete(plan, manifest, slot, credentials):
    missing = [sid for sid in plan["pending"] if not (ROOT / "author_reviews" / f"{sid}.json").is_file()]
    if missing:
        url, client = connection(credentials, slot)
        store = ROOT / "author_api" / slot
        with client:
            # Validate the newly selected credential on one real source before queuing more.
            process(missing[0], manifest, store, url, client)
            tasks = iter(missing[1:])
            with ThreadPoolExecutor(max_workers=3) as pool:
                active = set()
                while True:
                    while len(active) < 3:
                        sid = next(tasks, None)
                        if sid is None:
                            break
                        active.add(pool.submit(process, sid, manifest, store, url, client))
                    if not active:
                        break
                    finished, active = wait(active, return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()
    result = {}
    for sid in plan["pending"]:
        path = ROOT / "author_reviews" / f"{sid}.json"
        item = read(path)
        require(item["first_request"] == digest(read(KEYS / f"{sid}.json")), "Unbound terminal record")
        result[sid] = dict(sha256=sha(path), status=item.get("review", {}).get("status"),
                           first_status=item["first_status"], qa_status=item.get("qa_status"))
    freeze(RUN / "completion.json", dict(node=socket.gethostname().split(".")[0], plan=sha(RUN / "plan.json"),
           reused=len(plan["archived"]), terminal=len(result), usable=sum(bool(v["status"]) for v in result.values()),
           sources=result))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "run", "confirm"))
    cli.add_argument("--credential", choices=("primary", "backup"), default="primary")
    cli.add_argument("--env-file", type=Path, default=author.REPO / ".env")
    args = cli.parse_args()
    require(socket.gethostname().split(".")[0] == "node14", "Use the node14 source archive")
    if args.action == "prepare":
        prepare()
        return
    plan = read(RUN / "plan.json")
    runner_sha = sha(Path(__file__))
    if runner_sha != plan["runner"]:
        revision = read(RUN / "transport_runtime.json")
        require(revision["original_plan"] == sha(RUN / "plan.json") and revision["old_code"] == plan["runner"]
                and revision["new_code"] == runner_sha, "Unregistered transport change")
    require(sha(Path(author.__file__)) == plan["original_transport"]
            and sha(INPUTS / "manifest.json") == plan["inputs"], "Author runner or inputs changed")
    if args.action == "confirm":
        author.final.confirm(RUN, sha(RUN / "plan.json"))
        return
    with author.final.base.r.run_lock(ROOT / "author.lock"):
        author.final.base.runtime.wait_detached(RUN, sha(RUN / "plan.json"))
        complete(plan, read(INPUTS / "manifest.json"), args.credential, args.env_file)


if __name__ == "__main__":
    main()
