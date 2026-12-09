"""Reissue only the four supplemental skills with the initial expert writer."""
import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import signal
import time

import httpx

from scripts import run_matched_expansion_skills as m
from scripts.timed_retrieval_runtime import detached

vr, require = m.vr, m.require
OUT = m.author.ROOT / "solver_fixed33_original"
LOCAL = Path("results/solver_fixed33_1208/original")
EXPECTED = {"01", "02", "13", "17"}


def prepare():
    from scripts import prepare_fixed33_solver as f
    base = f.BLIND / "expert_skill_trial"
    bank = vr.read(Path("experiments/skill_transfer/operation_inputs.json"))
    inputs = [vr.read(p) for p in (base / "authoring/api/primary").glob("*/request.json")]
    template = {k: v for k, v in inputs[0].items() if k != "input"}
    require(len(inputs) == 22 and all(dict(template, input=x["input"]) == x for x in inputs),
            "Mixed original prompts")
    audit = vr.read(f.OUT / "audit.json")
    jobs = {}
    for i, key in enumerate(sorted(bank), 1):
        source = audit["authors"][key]
        if source["batch"] == base.name:
            require(source["prompt"] == vr.digest(template["instructions"]), "Writer drift")
            continue
        folder = f.STUDY / source["batch"]
        (name, record, card), = [(p.name, r, c) for p in (folder / "cards").glob("*.json")
                              for r in [vr.read(p)] for c in r["skills"] if f.card_id(c) == key]
        request = vr.read(folder / "requests" / name)
        require(vr.digest(request) == record["request"] and source["source"] == record["source"],
                "Source mismatch")
        history = json.loads(request["input"][0]["content"])["historical_record"]
        sub = history["historical_submission"]
        for k in ("sample_id", "max_rules_per_sample", "topics"):
            sub.pop(k, None)
        error = history["historical_audit"]["key_errors"][card["source_error"] - 1]
        passage = error["message" if i == 17 else "correction"]
        require(passage in str(error) and sub["question"] not in
                [r["messages"][1]["content"] for r in vr.read(f.OUT / "draft.json")["rows"]],
                "Unverified highlight")
        packet = dict(historical_record=history, highlighted_source_passage=passage)
        body = dict(template, input=[dict(role="user", content=json.dumps(packet, ensure_ascii=False))])
        require(not any(json.loads(x["input"][0]["content"]) == packet for x in inputs), "Already authored")
        jobs[f"{i:02}"] = dict(original=key, source=source["source"], response=body)
    require(set(jobs) == EXPECTED, "Unexpected scope")
    m.previous.immutable(LOCAL / "authors.json", jobs)
    print(vr.sha(LOCAL / "authors.json"))


def run(folder):
    pipe = folder / "credentials"
    os.mkfifo(pipe, 0o600)
    def expired(*_):
        raise TimeoutError("Credential handoff timed out")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(300)
    try:
        with pipe.open() as stream:
            settings = json.load(stream)
    finally:
        signal.alarm(0)
        pipe.unlink(missing_ok=True)
    require(settings["OPENAI_BASE_URL"].rstrip("/") == m.author.earlier.URL, "Endpoint mismatch")
    reviewed = set(vr.read(folder.parent.parent / "reviewed_empty.json")) if (OUT / "reviewed_empty.json").exists() else set()
    def send(item):
        key, job = item
        slots = [s for s in ("OPENAI_API_KEY", "BACKUP") if settings.get(s)]
        body = job["response"]
        root = OUT / "raw" / key
        saved = OUT / "cards" / (key + ".json")
        if saved.exists():
            require(vr.read(saved)["request"] == vr.digest(body), "Changed skill request")
            return
        m.previous.immutable(root / "request.json", body)
        for slot in slots.copy():
            path = root / (slot + ("" if folder.name == "1" else "-" + folder.name) + ".json")
            for prior in root.glob("*.json"):
                if prior.name == "request.json" or prior == path:
                    continue
                previous = vr.read(prior)
                require(previous["request"] == vr.digest(body), "Changed request")
                if previous.get("http_status") not in (401, 402, 403, 429, 502, 503, 504):
                    # Only a reviewed, interrupted stream with no text may be continued.
                    events = prior.with_suffix(".events.jsonl")
                    require(events.exists() and vr.sha(events) in reviewed and not previous.get("response")
                            and not any(json.loads(line).get("delta", "").strip()
                                        for line in events.read_text().splitlines()), "Review prior response first")
            if not path.exists():
                rec = dict(request=vr.digest(body), slot=slot, started=time.time())
                vr.atomic(path, rec)
                with httpx.Client(headers={"Authorization": "Bearer " + settings[slot]},
                                  follow_redirects=False) as client:
                    try:
                        with client.stream("POST", m.author.earlier.URL + "/responses", json=body,
                                           timeout=1200) as resp:
                            m.read_response_stream(resp, rec, path, started=time.monotonic(),
                                                   timeout=1200, save=vr.atomic)
                    except httpx.HTTPStatusError:
                        pass
            rec = vr.read(path)
            require(rec["request"] == vr.digest(body), "Request drift")
            if rec.get("http_status") in (401, 402, 403, 429):
                print(key, slot, rec["http_status"], flush=True)
                slots.remove(slot)
                continue
            res = rec.get("response") or {}
            require(res.get("status") == "completed" and res["model"] == body["model"]
                    and res["reasoning"]["effort"] == "medium", "Incomplete response")
            text = "".join(p["text"] for msg in res["output"] if msg["type"] == "message"
                           for p in msg["content"] if p["type"] == "output_text")
            m.save_skill(OUT, key, body, text, path)
            break
        else:
            raise ValueError("No working project credential")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(send, sorted(vr.read(OUT / "authors.json").items())))


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        stage, fingerprint, number = sys.argv[1:]
        m.solver.check_host()
        require(stage in ("run", "confirm") and vr.sha(OUT / "authors.json") == fingerprint
                and set(vr.read(OUT / "authors.json")) == EXPECTED, "Invalid release")
        detached(OUT, int(number), vr.digest([fingerprint, vr.sha(Path(__file__))]), run,
                 stage == "confirm", check_host=m.solver.check_host)
