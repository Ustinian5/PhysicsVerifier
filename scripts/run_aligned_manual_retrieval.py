"""Repeat the registered public 20-question manual selection and its quantity controls."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts import prepare_aligned_manual_materials as materials
from scripts import queue_aligned_historical_checks as queue
from scripts import run_manual_retrieval_pilot as original

run, h, vr, require = queue.run, queue.h, queue.vr, queue.require
SOURCE, OUT = materials.SOURCE, materials.OUT
SELECTION = Path("experiments/manual_retrieval_alignment/selection.json")
MODES = ("bm25", "manual", "count")
VARIANTS = [a + "_" + mode for a in run.ARMS for mode in MODES]
PORT = 19449


def archives(sid, variant):
    arm = variant.rsplit("_", 1)[0]
    row = {"id": sid}
    for mode in dict.fromkeys([variant, *(arm + "_" + m for m in MODES)]):
        directory = SOURCE / "count_control" if mode.endswith("_count") else SOURCE
        for gpu in original.GPUS:
            folder = directory / f"gpu{gpu}" / mode
            anchor = run.archive_check(folder,"step","formal",row,arm)
            if (folder / "records" / (vr.digest(sid) + ".json")).exists() and (anchor/"request.json").is_file():
                yield folder
    for folder in [h.BASE / f"aligned_step_{arm}_1212", *run.sources("step", arm)]:
        if run.step.base.path_for(folder, "formal", arm, row).exists():
            yield folder


def packet(row, variant, stores, selection, tok):
    prepared, _ = original.prefix(row)
    if prepared is None:
        return None, None
    arm, mode = variant.rsplit("_", 1)
    memory = stores[arm]
    flat = memory.memory if arm == "rule_tree" else memory
    count = lambda msgs: len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))

    def render():
        p = run.step.base.p.reference_packet(original.public(row), arm, prepared["queries"], memory,
                                              count, english=True)
        ret = p["retrieval"]
        require(not ret["omitted"] and [i["id"] for i in ret["ranked"]] == ret["provided_complete_ids"]
                and len(p["references"]) <= 6, "Incomplete reference packet")
        return p

    if mode == "bm25":
        return render(), prepared
    ids = selection[arm][row["id"]]
    if mode == "count":
        ids = render()["retrieval"]["provided_complete_ids"][:len(ids)]
        require(len(ids) == len(selection[arm][row["id"]]), "Too few retrieved items for count control")
    hits = [dict(id=s, title=flat.docs[s]["title"], score=float(len(ids)-i)) for i,s in enumerate(ids)]
    if arm == "rule_tree":
        scope = patch.object(memory, "retrieve", return_value=(hits, dict(routes=[], flat_fallback=False)))
    else:
        scope = patch.object(memory, "search", return_value=hits)
    with scope:
        value = render()
    value["retrieval"]["algorithm"] = "manual_existing_library_selection" if mode == "manual" else "bm25_quantity_control"
    return value, prepared


def prepare(tok):
    parent = vr.read(SOURCE / "plan.json")
    old = parent["configuration"]
    public = vr.read(SOURCE / "cohort_public.json")
    rows = vr.read(SOURCE / "inputs_private.json")
    require([original.public(r) for r in rows] == public["public_inputs"] and
            public["sample_ids"] == old["sample_ids"] and len(rows) == 20 and not old["online_reference_visible"]
            and vr.sha(SOURCE / "inputs_private.json") == old["dependencies"][str(SOURCE / "inputs_private.json")],
            "Original public panel changed")
    reviewed, selection, stores = vr.read(SELECTION), {}, {}
    for arm in run.ARMS:
        candidates = OUT / (arm + "_candidates.json")
        bank = run.materials.OUT / (run.materials.NAMES[arm] + ".json")
        release = reviewed[arm]
        require(vr.sha(candidates) == release["candidates"] and vr.sha(bank) == release["source"]
                and vr.sha(SOURCE / "cohort_public.json") == release["cohort"]
                and [r["id"] for r in release["rows"]] == public["sample_ids"], "Manual material release drift")
        selection[arm] = {r["id"]:r["ids"] for r in release["rows"]}
        for r, candidate in zip(release["rows"], vr.read(candidates)["rows"], strict=True):
            require(r["id"] == candidate["id"] and r["scope"] and len(r["ids"]) == len(set(r["ids"])) <= 6
                    and set(r["ids"]) <= {c["id"] for c in candidate["candidates"]}, "Unreviewed selection")
        cls = run.step.base.p.TreeMemory if arm == "rule_tree" else run.step.base.p.FlatMemory
        stores[arm] = cls(vr.read(bank))
    delivery = {}
    for row in rows:
        sid = row["id"]
        delivery[sid] = {}
        for variant in VARIANTS:
            p, _ = packet(row, variant, stores, selection, tok)
            if p is None:
                delivery[sid][variant] = dict(prepare_failure=True, provided=[])
                continue
            arm = variant.rsplit("_", 1)[0]
            origin = next(archives(sid, variant))
            old_turn = run.archive_check(origin, "step", "formal", row, arm)
            previous = vr.read(old_turn / "request.json")["request"]
            base_raw = vr.read(old_turn / "response.sse")
            count = lambda msgs: len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))
            actual = len(base_raw["prompt_token_ids"]) + count(p["messages"]) - count(previous["messages"])
            require(actual + old["limits"]["output_tokens_per_sample"] <= old["limits"]["context_window"],
                    "Insufficient context for a complete manual comparison")
            prefix = run.step.base.p.continuation_messages(original.public(row), original.prefix(row)[0]["queries"],
                                                              [], arm=arm, english=True)
            require(p["messages"][:-1] == prefix[:-1] and
                    p["messages"][-1]["content"].partition("\n")[2] == prefix[-1]["content"].partition("\n")[2],
                    "CHECK changed outside reference materials")
            delivery[sid][variant] = dict(messages_sha256=vr.digest(p["messages"]),
                provided=p["retrieval"]["provided_complete_ids"], material_tokens=p["retrieval"]["reference_tokens"],
                input_tokens=actual)
    run.save(OUT / "delivery_plan.json", delivery)
    cfg = {k:old[k] for k in ("model","limits","fixed_harmony_date","online_reference_visible","sample_ids",
                              "roots","judge_policy","prompt_profile","max_items")}
    cfg.update(api_base=f"http://127.0.0.1:{PORT}/v1", parent_plan=vr.sha(SOURCE / "plan.json"),
               original_count_plan=vr.sha(SOURCE / "count_control/plan.json"),
               selection=vr.sha(SELECTION), full_delivery=vr.sha(OUT / "delivery_plan.json"),
               family=vr.sha(run.materials.OUT / "family.json"), arms=["pure", *VARIANTS])
    plan = dict(configuration=cfg, configuration_sha256=vr.digest(cfg))
    run.save(OUT / "plan.json", plan)
    return plan, rows, stores, selection, delivery


def pure(row, tok):
    meta, = SOURCE.glob("gpu*/pure/records/" + vr.digest(row["id"]) + ".json")
    value = vr.read(meta)
    path = Path(value["path"])
    where = path.parent / "turn_01"
    req = vr.read(where / "request.json")["request"]
    raw = vr.read(where / "response.sse")
    require(vr.sha(path) == value["sha256"] and req["messages"] == run.step.base.p.direct_messages(original.public(row))
            and raw["model"] == req["model"] == run.step.base.r.EXPECTED_MODEL and req["temperature"] == 0
            and req["reasoning_effort"] == "medium", "Historical pure control drift")
    run.step.base.en.verify_visible_users(tok.decode(raw["prompt_token_ids"], skip_special_tokens=False), req["messages"])
    return dict(value, archive=str(meta), archive_sha256=vr.sha(meta))


@contextmanager
def archived_judgments():
    native = run.final.request_once

    def request(root, folder, messages, limit, validator, plan, tok, client, **kwargs):
        require(root == OUT/"blind_scoring" and folder.parent == root/"judgments", "Unexpected judge cache")
        origins = [folder.resolve()] if folder.is_symlink() else [
            base / f"gpu{gpu}/blind_scoring/judgments" / folder.name
            for base in (SOURCE, SOURCE/"count_control") for gpu in original.GPUS]
        for origin in origins:
            f = origin/"result.json"
            if not f.is_file() or (folder.exists() and not folder.is_symlink()):
                continue
            saved = vr.read(f)
            body = vr.read(origin/"request.json")["request"]
            if (body["messages"], body["max_tokens"]) != (messages, limit):
                continue
            historical = dict(configuration=plan["configuration"], configuration_sha256=saved["configuration_sha256"])
            result = run.final.saved_request(origin, messages, limit, validator, historical, available=kwargs["available"])
            h.paired.link_frozen(folder, origin)
            return result
        return native(root, folder, messages, limit, validator, plan, tok, client, **kwargs)

    with patch.object(run.final, "request_once", request):
        yield


def score(plan, rows):
    details, counts = {}, {}
    for v in plan["configuration"]["arms"]:
        saved = [vr.read(OUT / v / "records" / (vr.digest(r["id"]) + ".json")) for r in rows]
        require(all(vr.sha(Path(s["path"])) == s["sha256"] for s in saved), "Changed manual raw result")
        details[v] = [s["detail"] for s in saved]
        counts[v] = sum(bool(s.get("delivery",{}).get("provided")) for s in saved)
    scores = {v:original.engine.lines.judge.match.summarize(d) for v,d in details.items()}
    require(scores["pure"] == vr.read(SOURCE / "summary.json")["scores"]["pure"], "Original pure score changed")
    pairs = [(v, "pure") for v in VARIANTS] + [(a+"_"+m, a+"_"+n) for a in run.ARMS
             for m,n in (("manual","bm25"),("manual","count"),("bm25","count"))]
    comparisons = {a+"__vs__"+b:original.engine.stepstats.paired_f1(details[b],details[a]) for a,b in pairs}
    run.save(OUT / "details.json", details)
    run.save(OUT / "release.json", json.loads(json.dumps(dict(plan=vr.sha(OUT/"plan.json"),
             questions=len(rows), delivered=counts, scores=scores, comparisons=comparisons,
             details=vr.sha(OUT/"details.json"), original_judge="frozen first-pass line judge"))))


def run_checks(stage, gpu):
    tok = h.pilot.tokenizer()
    with patch.object(run.step.base.p, "REFERENCE_TOKEN_CAP", 131072):
        plan, rows, stores, selection, delivery = prepare(tok)
        for row in rows:
            run.save(OUT / "pure/records" / (vr.digest(row["id"]) + ".json"), pure(row, tok))
        def idle():
            s = h.node.host.resources()
            return h.node.host.idle_card(dict(s,gpus=[g for g in s["gpus"] if int(g[0]) == gpu]))
        queue.wait_for(idle, OUT/"STOP", OUT/"progress.json", "waiting_for_idle_gpu")
        with (run.pool.replica_service(stage, gpu, PORT, OUT/"STOP", plan["configuration_sha256"],
                                       plan["configuration"]["fixed_harmony_date"]) as url,
              httpx.Client(trust_env=False) as client, archived_judgments(), patch.object(original, "OUT", OUT),
              patch.object(original, "packet_for", packet)):
            require(url == plan["configuration"]["api_base"], "Manual service endpoint changed")
            for i,row in enumerate(rows):
                known = {}
                for variant in VARIANTS:
                    sid = row["id"]
                    record = OUT/variant/"records"/(vr.digest(sid)+".json")
                    arm = variant.rsplit("_",1)[0]
                    item = delivery[sid][variant]
                    key = (arm,item.get("messages_sha256"))
                    if record.is_file():
                        saved = vr.read(record)
                    elif key in known:
                        saved = dict(known[key], delivery=item, identical_current_input=True)
                        run.save(record, saved)
                    else:
                        origins = list(archives(sid, variant))
                        archive = next((o for o in origins if (f:=run.archive_check(o,"step","formal",row,arm)/"request.json").is_file()
                                        and vr.digest(vr.read(f)["request"]["messages"]) == key[1]), origins[0])
                        folder = OUT/variant
                        with patch.object(h.replay, "ARM", arm), h.replay.recorded_transport(folder, archive, strict=False):
                            path, result, _ = original.check_one(folder,row,variant,plan,stores,selection,tok,client)
                        if not item.get("prepare_failure"):
                            where = path.parent/"turn_02"
                            run.verify_delivery(where, dict(messages=key[1], input_tokens=item["input_tokens"]), "step", tok)
                        saved = original.engine.score_step_one(OUT/"blind_scoring", row, path, result, plan, tok, client)
                        saved.update(delivery=item, historical_request_archive=str(archive))
                        run.save(record, saved)
                    require(vr.sha(Path(saved["path"])) == saved["sha256"], "Resume record differs from source")
                    known[key] = saved
                    vr.atomic(OUT/"progress.json", dict(question=i+1, total=len(rows), variant=variant))
        score(plan, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=4)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    sig = vr.digest([vr.sha(Path(__file__)),vr.sha(SELECTION),vr.sha(run.materials.OUT/"family.json"),args.gpu])
    h.runtime.detached(OUT/"execution",args.attempt,sig,lambda stage:run_checks(stage,args.gpu),args.confirm)
