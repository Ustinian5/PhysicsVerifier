"""Replay and bind the native empty candidate to the same replicate's no-material control."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import rerun_expert_applications as engine

native = engine.native
read, check, save, vr = engine.read, engine.check, engine.save, engine.vr
old = engine.original["native"]
new = engine.output("native")
audit = engine.sources / "native_empty_control"
NAMES = ["request.json", "raw.json", "result.json"]


def seed_proofs(root):
    proofs = []
    for deploy in sorted(root.glob("services/*/deployment.json")):
        log = deploy.parent / "service.log"
        if not log.exists():
            continue
        config = next(line for line in log.open(errors="replace") if "seed=42" in line)
        info = read(deploy)
        check(info["fixed_date"] == "2026-11-03" and info["model"] == engine.wire.MODEL, deploy)
        proofs.append(dict(deployment=str(deploy), deployment_sha256=vr.sha(deploy),
                           server_seed=42, engine_configuration_line_sha256=vr.digest(config)))
    check(proofs, root)
    return proofs


def replay(sid, rep):
    case = Path("samples") / str(rep) / sid
    verified = {}
    with TemporaryDirectory(dir=audit) as tmp:
        root = Path(tmp)
        for name in ("candidate_materials.json", "public.json"):
            (root / name).symlink_to(new / name)

        def call(folder, stage, data, kind, schema, ctx):
            body = engine.wire.make_body(native.prompt(kind, schema), data, schema, native.LIMITS[kind])
            rel = folder.relative_to(root)
            if rel.parts[0] == "shared":
                src = old / rel
            else:
                tail = rel.relative_to(case / "rule")
                src = old / case / "none" / tail
            key = vr.digest(body)
            item = src / "requests" / stage / "items" / key
            state = read(src / "states" / (stage + ".json"))
            result = read(item / "result.json")
            check(read(item / "request.json") == body and state["key"] == key == result["source_key"], item)
            check(result["raw_sha256"] == vr.sha(item / "raw.json") and state["raw_sha256"] == result["raw_sha256"]
                  and result["request_sha256"] == vr.sha(item / "request.json"), item)
            check(body["model"] == read(item / "raw.json")["model"] == engine.wire.MODEL, item)
            if rel.parts[0] == "samples":
                tag = str(tail / stage)
                verified[tag] = dict(key=key, source=str(item), state=str(src / "states" / (stage + ".json")),
                                     model=body["model"], temperature=body["temperature"], top_p=body["top_p"],
                                     request_seed=body.get("seed"), server_seed=42, raw=result["raw_sha256"],
                                     request=result["request_sha256"])
            return state

        with patch.object(native, "ROOT", root), patch.object(native, "MATERIALS", ["rule"]), patch.object(native, "call", call):
            native.one(sid, rep, None)
        generated = read(root / case / "result.json")["arms"]["rule"]
        check(generated == read(old / case / "result.json")["arms"]["none"], "full native replay")
        check(len(verified) == 5, "expected all five matching calls")
    return generated, verified


def preserve_first(case):
    first = audit / "superseded"
    original = new / case
    first.mkdir(parents=True, exist_ok=True)
    folder = first / "rule"
    result = first / "result.json"
    if not folder.exists():
        check((original / "rule").is_dir(), "first branch absent")
        shutil.move(str(original / "rule"), folder)
    if not result.exists():
        check((original / "result.json").is_file(), "first result absent")
        shutil.move(str(original / "result.json"), result)
    return folder, result


def bind():
    check((new / "STOP").exists(), "paused supervisor required")
    engine.verify("native")
    audit.mkdir(exist_ok=True)
    rows = read(new / "routing.json")
    empty = [sid for sid, row in rows.items() if not row["applied"]]
    check(len(empty) == 1, "unexpected routing")
    sid = empty[0]
    check(read(new / "candidate_materials.json")[sid]["rule"] == {}, "rule must be genuinely empty")
    rep_data = [replay(sid, rep) for rep in range(2)]
    sources = [seed_proofs(path) for path in (old, new)]
    case0 = Path("samples/0") / sid
    first, first_result = preserve_first(case0)
    differences = {}
    for rep, (accepted, verified) in enumerate(rep_data):
        case = Path("samples") / str(rep) / sid
        for stage, spec in verified.items():
            src = Path(spec["source"])
            tail = Path(stage).parent
            stage_name = Path(stage).name
            folder = new / case / "rule" / tail
            item = folder / "requests" / stage_name / "items" / spec["key"]
            for name in NAMES:
                engine.evidence_link(src / name, item / name)
            save(item / "reuse.json", dict(original=str(src), raw=spec["raw"], request=spec["request"]))
            engine.evidence_link(Path(spec["state"]), folder / "states" / (stage_name + ".json"))
            engine.evidence_link(src.parents[3] / "request_meta" / (stage_name + ".json"),
                                 folder / "request_meta" / (stage_name + ".json"))
            if rep == 0:
                stale = next((first / tail / "requests" / stage_name / "items").glob("*/raw.json"))
                differences[stage] = dict(original_slot=str(new / case / "rule" / tail / "requests" / stage_name),
                    first_request=stale.parent.name, first_raw=vr.sha(stale), archived_path=str(stale),
                    original_response_path=str(stale.resolve()), accepted_key=spec["key"],
                    same_request=stale.parent.name == spec["key"], accepted_raw=spec["raw"],
                    originally_generated_for_new_slot=not stale.is_symlink())
        for mode in native.MODES:
            f = new / case / "rule" / mode / "actual_tool.json"
            save(f, accepted["results"][mode]["actual_tool"])
        if rep == 0:
            publication = read(first_result)
            check(publication["arms"]["none"] == accepted, "changed control")
            publication["arms"]["rule"] = accepted
            save(new / case / "result.json", publication)
    save(audit / "receipt.json", dict(target=sid, plan=vr.sha(new / "plan.json"), effective_arm="same-repeat none",
        sources=sources, original_assembled_output=dict(path=str(first_result), sha256=vr.sha(first_result)),
        first_attempt= differences, verified_by_repeat=[verified for _, verified in rep_data],
        acceptance="Reconstructed each complete native request from the empty rule including shared inputs, task, separate modes and downstream confirmations. Verified byte-identical requests against same-repeat none before binding its response. Full structured publication equals the same-repeat control. Seed omitted by the request in both roles; server seed 42.",
        calls_added=0, intent=len(rows), delivered=sum(row["applied"] for row in rows.values())))


if __name__ == "__main__":
    with engine.application.m.c.r.t.p.final.base.r.run_lock(new / "active.lock"):
        bind()
