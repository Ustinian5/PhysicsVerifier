"""Replace the answer-bearing item on paper 27 and execute only its three new checks."""
import argparse
import json
from pathlib import Path

from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import run_multi_position33 as run

study, base, runner = run.study, run.base, run.runner
old, require, write = run.old, run.require, run.write
COMMON = "f37454a74881d074657bf956794c2712ed22376c327b28f1834b8004c68beca8"
OMIT = "exp_ec94e5f7103b889b"
RESTORE = "exp_6ac89f9a1fc92267"
ROOT = study.ROOT/"paper27"
ORDER = ("U", "V", "L")
ENDPOINT = "http://127.0.0.1:18083/v1"


def corrected(req, links):
    """Keep the original quote and its ordinal. Use the second, independently verified link."""
    field = run.direct.FIELD
    obj = json.loads(req["messages"][1]["content"])
    anchor = obj["Designated step"]
    pair = study.prompts(req, links)
    require([v["id"] for v in obj[field]] == ["exp_4b9a4e3a587cff05", OMIT, RESTORE]
            and anchor["rule"] == OMIT and links == [dict(ids=[RESTORE], roots=["E1"],
            location={f: anchor[f] for f in ("quote", "occurrence")})], "Changed removal or matching")
    retained = [v for v in obj[field] if v["id"] != OMIT]
    obj[field] = retained
    anchor["rule"] = RESTORE
    pair["L"] = study.app.prior._messages(study.app.PROMPT, obj)
    multi = json.loads(pair["V"][1]["content"])
    multi[field] = retained
    pair["V"] = study.app.prior._messages(study.PROMPT, multi)
    pairs = {a: pair[a] for a in ORDER}
    require(OMIT not in str(pairs) and len({digest(m) for m in pairs.values()}) == 3, "Unsafe inputs")
    for msg in pairs.values():
        base.checker.assert_no_control_tokens(msg)
    return pairs


def material():
    data, papers = study.source()
    paper = papers["27"]
    row = data["rows"][26]
    matched, checks = study.stage(3, "audit")
    require(not matched["27.2"]["neutral"] and not checks["27.2"]["neutral"]
            and not checks["27.1"]["result"] == "conflict"
            and matched["27.3"]["neutral"] and checks["27.3"]["neutral"] and checks["27.3"]["grounded"]
            and checks["27.3"]["result"] == "conflict" and matched["27.3"]["root"] == "E1"
            and matched["27.3"]["location"] == paper["location"], "Unverified replacement")
    links = [dict(ids=[RESTORE], roots=["E1"], location=paper["location"])]
    req = data["parent_requests"][26]
    messages = corrected(req, links)
    control = read(old.ROOT/"published_checks.json")[26]
    require(control["id"] == row["id"] and control["arm"] == "N" and not control["diagnostics"]
            and not control["failed"] and len(row["gt"]) == 4 and data["targets"][26] == "E1"
            and old.remove_rules(req["messages"]) == read(old.ROOT/"checks/N"/row["id"]/"request.json")["request"]["messages"],
            "Wrong original N")
    return dict(row=row, number=27, links=links, messages=messages, N=control,
                baseline=read(old.ROOT/"codex/results.json")["rows"][26],
                old_L=digest(req), original=study.SOURCE, removed=OMIT)


def stamp(data):
    require(digest(base.judge.contract()) == run.direct.JUDGE and data["removed"] == OMIT
            and set(data["messages"]) == set(ORDER) and OMIT not in str(data["messages"]), "Unregistered material")
    return dict(common=COMMON, code=sha(Path(__file__)), source=digest(data), number=27, order=list(ORDER),
                judged_by=run.direct.JUDGE, reuse="N only", replacement=RESTORE,
                schedule={a: digest(data["messages"][a]) for a in ORDER})


def verify(out):
    data = read(out/"inputs.json")
    require(read(out/"freeze.json") == stamp(data)
            and sha(out.parent/"common32/freeze.json") == COMMON, "Different batch")
    return data


def measure(out, tokenizer=None, client=None):
    data = verify(out)
    row = data["row"]
    sid = row["id"]
    cfg = base.judge.contract()
    freeze = sha(out/"freeze.json")
    config = dict(model=cfg["model"], fixed_harmony_date=cfg["fixed_harmony_date"], limits=cfg["limits"],
                  api_base=ENDPOINT, online_reference_visible=False, freeze=freeze)
    plan = dict(configuration=config, configuration_sha256=digest(config))
    records = {(sid, "N"): data["N"]}
    for index, arm in enumerate(ORDER, 1):
        path = out/"checks"/arm/sid
        msg = data["messages"][arm]
        require(not (out/"STOP").exists() and (client is not None or (path/"result.json").exists()),
                "Stopped or missing")
        write(path/"endpoint.json", ENDPOINT)
        saved = base.transport.request_once(out, path, msg, 16384, run.direct.validate, plan, tokenizer, client,
                                            available=cfg["limits"]["request_timeout_seconds"])
        require(read(path/"request.json")["request"] == old.experiment.prep.body(msg, cfg["model"])
                and saved["input_sha256"] == digest(msg) and not saved["resampled"]
                and saved["status"] in ("complete", "content_failure"), "Invalid request")
        records[sid, arm] = dict(id=sid, arm=arm, diagnostics=saved["value"] or [], status=saved["status"],
                                 failed=saved["status"] == "content_failure", sha256=sha(path/"result.json"))
        if client is not None:
            atomic(out/"progress.json", dict(completed=index, total=len(ORDER)))
    write(out/"published_checks.json", [records[sid, a] for a in run.ARMS])
    source = dict(arms=list(run.ARMS), freeze_sha256=freeze, checks_sha256=sha(out/"published_checks.json"))
    coverage = dict(evaluated_questions=1, evaluated_active_roots=4)
    cfg, release, jobs = base.judge.bind(out/"scoring", ([row], records, coverage, source), out/"blind_judge")
    values = {}
    for n, (k, (row, msg)) in enumerate(jobs.items(), 1):
        require(not (out/"STOP").exists(), "Stopped")
        saved = base.judge.request(out/"blind_judge", k, row, msg, cfg, ENDPOINT, client, tokenizer)
        require(saved and saved["status"] in ("complete","content_failure"), "Missing judgment")
        values[k] = saved["value"] if saved["status"] == "complete" else dict(
            location_status="content_failure", reason=saved["reason"], span=None,
            effective_decision=dict(disposition="unclear", root_ids=[], source_quote="",
                                    rationale="No usable first-round judgment."))
        if client is not None:
            atomic(out/"scoring/progress.json", dict(completed=n, total=len(jobs)))
    write(out/"scoring/decisions.json", values)
    report = dict(freeze=freeze, new=len(values), publication=digest(release), decisions=digest(values))
    write(out/"readout.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare","verify","run","confirm"])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        data = material()
        write(ROOT/"inputs.json", data)
        write(ROOT/"freeze.json", stamp(data))
        out = ROOT
    else:
        common, on13, check = run.host()
        require(not on13, "Use the registered deployment")
        out = common.parent/ROOT.name
    verify(out)
    signature = sha(out/"freeze.json")
    if args.action in ("prepare","verify"):
        print(signature)
        return

    def execute(folder):
        import httpx
        from transformers import AutoTokenizer
        service = common/"attempts/1"
        dep = read(service/"deployment.json")
        host = runner.server.host
        cfg = base.judge.contract()
        require(dep["configuration_sha256"] == COMMON and dep["port"] == 18083
                and dep["fixed_date"] == cfg["fixed_harmony_date"] == read(service/"service/startup.json")["fixed_harmony_date"]
                and dep["model"] == cfg["model"] and host.owned_listener(dep["pid"])
                and host.final.base.runtime.process_identity(dep["pid"]) == dep["start"]
                and not (common/"STOP").exists() and not (service/"release.json").exists(),
                "No live matching deployment for this batch")
        write(folder/"service.json", dict(deployment=sha(service/"deployment.json"), parent=COMMON))
        tokenizer = AutoTokenizer.from_pretrained(host.HOT/"models/gpt-oss-120b", local_files_only=True)
        with httpx.Client(trust_env=False) as client:
            models = client.get(ENDPOINT+"/models", timeout=10).json()["data"]
            require([v["id"] for v in models] == [cfg["model"]], "Model unavailable")
            measure(out, tokenizer, client)
        require(measure(out) == read(out/"readout.json"), "Replay mismatch")
        write(folder/"replay.json", dict(result=sha(out/"readout.json"), freeze=signature))

    runner.detached(out, args.attempt, signature, execute, args.action=="confirm", check_host=check)


if __name__ == "__main__":
    main()
