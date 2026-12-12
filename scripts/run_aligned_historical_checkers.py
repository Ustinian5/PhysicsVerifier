"""Re-evaluate the frozen 99/467 cohorts with family-filtered, complete native materials."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts import prepare_checker_alignment as materials
from scripts import reference_review_pool as pool
from scripts import run_rag_context_ablation as full_rag

h = materials.historical
step, final, paired, structured = h.step, h.final, h.paired, h.structured
vr, require, save = h.vr, h.require, h.final.immutable
ARMS = tuple(materials.NAMES)
INITIAL_RUNNER = "7ec3d9efc9165d820d75840c5c62e5937ecdb3469e8e7778a49a136d333ec193"


def sources(task, arm):
    if task == "final":
        return ([h.BASE / "published_tree_final_1211"] if arm == "rule_tree" else []) + [h.OLD_FINAL]
    supplements = {"case_rag": [full_rag.OUT, full_rag.SOURCE],
                   "rule_tree": [h.BASE / "published_tree_step_1211"], "flat_skills": []}
    return supplements[arm] + [h.OLD_STEP]


def bind(out, task, arm, port):
    old_root = h.OLD_STEP if task == "step" else h.OLD_FINAL
    parent = vr.read(old_root / "plan.json")
    require(vr.sha(old_root / "plan.json") == (paired.STEP_PLAN if task == "step" else paired.FINAL_PLAN),
            "Original population changed")
    name = materials.NAMES[arm]
    store = materials.OUT / (name + ".json")
    family = vr.read(materials.OUT / "family.json")
    require(family["catalog"] == vr.sha(h.current_catalog()) == h.RELEASE, "Wrong source release")
    if arm != "rule_tree":
        receipt = vr.read(materials.OUT / (name + "_receipt.json"))
        require(receipt["retained"] == vr.sha(store) and receipt["family"] == vr.sha(materials.OUT / "family.json"),
                "Unbound source filter")
    else:
        require(sum(len(t["rules"]) for d in vr.read(store)["domains"] for t in d["topics"])
                == family["tree_edits"]["kept_leaves"], "Filtered catalog changed")
    paired.link_frozen(out / store.name, store)
    old = parent["configuration"]
    common = dict(api_base=f"http://127.0.0.1:{port}/v1", reference_token_cap=None,
                  material_policy="all positively ranked complete items, up to six, after common source exclusions",
                  family_exclusions_sha256=vr.sha(materials.OUT / "family.json"),
                  original_catalog_sha256=h.RELEASE, history_plan=vr.sha(old_root / "plan.json"),
                  runner_sha256=vr.sha(Path(__file__)))
    if task == "step":
        cfg = {k: old[k] for k in h.replay.CONDITIONS}
        paired.link_frozen(out / "inputs.json", old_root / "inputs.json")
        cfg.update(arms=["pure", arm], prepare_arms=[arm], planned_checks=99, human_gold=False,
                   inputs_sha256=vr.sha(out / "inputs.json"), **{name + "_sha256": vr.sha(store)}, **common)
    else:
        keep = ("pilot_inputs", "inputs", "bench_release", "labels_private", "dispositions")
        for key in keep:
            paired.link_frozen(out / (key + ".json"), old_root / (key + ".json"))
        released = {k: old["released_files"][k] for k in keep} | {name: vr.sha(store)}
        cfg = dict(old, released_files=released, evaluated_arms=["pure", arm], material_source=str(materials.OUT),
                   **common)
    require(not cfg["online_reference_visible"] and cfg["limits"]["context_window"] == 131072,
            "Target references must remain hidden")
    if (out / "plan.json").exists():
        recorded = vr.read(out / "plan.json")["configuration"]["runner_sha256"]
        if recorded != cfg["runner_sha256"]:
            require(recorded == INITIAL_RUNNER, "Unrecognized original packet renderer")
            save(out / "archive_path_amendment.json", dict(planned_runner=recorded,
                 execution_runner=cfg["runner_sha256"], change="Resolve saved archive names via the original source registry.",
                 frozen_plan=vr.sha(out / "plan.json")))
            cfg["runner_sha256"] = recorded
    plan = dict(configuration=cfg, configuration_sha256=vr.digest(cfg))
    save(out / "plan.json", plan)
    if task == "step":
        paired.step_prefixes(out, old_root, plan)
    else:
        require(final.verify(out) == plan, "Final input receipt drift")
    return plan


def rows(task, cfg):
    if task == "step":
        items = [r for r in vr.read(h.OLD_STEP / "inputs.json") if r["id"] in cfg["sample_ids"]]
        require([r["id"] for r in items] == cfg["sample_ids"] and len(items) == 99, "Step denominator drift")
        return [("controls", cfg["controls"]), ("formal", items)]
    items = final.eligible_inputs(vr.read(h.OLD_FINAL / "inputs.json"), cfg)
    require(len(items) == 467, "Final denominator drift")
    return [("pilot", vr.read(h.OLD_FINAL / "pilot_inputs.json")), ("formal", items)]


def archive_check(root, task, phase, row, arm):
    if task == "step":
        return step.base.path_for(root, phase, arm, row).parent / "turn_02"
    return root / phase / arm / vr.digest(row["id"])[:24] / "check"


def preflight(out, task, arm, plan, tokenizer, store):
    cfg = plan["configuration"]
    archive_roots = sources(task, arm)
    receipts = {}

    def count(msgs):
        extra = dict(reasoning_effort="medium") if task == "final" else {}
        return len(tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **extra))

    for phase, batch in rows(task, cfg):
        for row in batch:
            sid = row["id"]
            if task == "step":
                key = h.OLD_STEP / "queries" / vr.digest(sid)[:24] / "result.json"
                if not key.is_file():
                    require(phase == "formal" and vr.read(step.base.path_for(h.OLD_STEP, phase, arm, row))
                            .get("failure_stage") == "prepare", "Unaccounted shared query")
                    receipts[phase + "/" + sid] = dict(query_failed=True)
                    continue
                queries = vr.read(key)["queries"]
                packet = step.base.p.reference_packet(row, arm, queries, store, count, english=True)
            else:
                prefix = vr.read(h.OLD_FINAL / phase / "queries" / vr.digest(sid)[:24] / "result.json")
                if prefix["status"] != "complete":
                    require(phase == "formal" and prefix["status"] == "content_failure", "Invalid shared query")
                    receipts[phase + "/" + sid] = dict(query_failed=True)
                    continue
                packet = final.p.reference_packet(row, arm, prefix["value"], store, count, english=True)
            retrieval, messages = packet["retrieval"], packet["messages"]
            ids = [r["id"] for r in retrieval["ranked"]]
            require(not retrieval["omitted"] and ids == retrieval["provided_complete_ids"]
                    and len(ids) == len(set(ids)) <= 6, "Complete delivery does not fit for " + sid)
            baseline = match = None
            for root in archive_roots:
                path = archive_check(root, task, phase, row, arm)
                if not (path / "request.json").is_file():
                    continue
                req = vr.read(path / "request.json")["request"]
                if baseline is None:
                    baseline = (path, req)
                if messages == req["messages"]:
                    match = root
                    break
            require(baseline is not None, "Missing archived CHECK anchor for " + sid)
            anchor, req = baseline
            raw = vr.read(anchor / ("response.sse" if task == "step" else "raw.json"))
            actual = len(raw["prompt_token_ids"]) + count(messages) - count(req["messages"])
            require(actual + cfg["limits"]["output_tokens_per_sample"] <= cfg["limits"]["context_window"],
                    "Real service context would omit material for " + sid)
            receipts[phase + "/" + sid] = dict(query_failed=False, ids=ids, messages=vr.digest(messages),
                    input_tokens=actual, raw_source=match.name if match else None)
    save(out / "delivery_plan.json", dict(plan=plan["configuration_sha256"], records=receipts))
    return receipts


def verify_delivery(path, item, task, tokenizer):
    req = vr.read(path / "request.json")["request"]
    raw = vr.read(path / ("response.sse" if task == "step" else "raw.json"))
    require(vr.digest(req["messages"]) == item["messages"] and raw["model"] == req["model"]
            and len(raw["prompt_token_ids"]) == raw["usage"]["prompt_tokens"] == item["input_tokens"],
            "Served CHECK differs from the registered delivery")
    step.base.en.verify_visible_users(tokenizer.decode(raw["prompt_token_ids"], skip_special_tokens=False), req["messages"])


def run_step(out, folder, arm, plan, tok, store, records, gpu, port):
    cfg = plan["configuration"]
    with (pool.replica_service(folder, gpu, port, out / "STOP", plan["configuration_sha256"], cfg["fixed_harmony_date"]) as url,
          httpx.Client(trust_env=False) as client, patch.object(h.replay, "ARM", arm),
          patch.object(full_rag, "ARM", arm), step.a.configured(out, tok),
          h.replay.step_check_format.checks(out, dict(phase=None, group=None, id=None), None)):
        require(url == cfg["api_base"], "Different step endpoint")
        for phase, items in rows("step", cfg):
            for i, row in enumerate(items, 1):
                require(not (out / "STOP").exists(), "STOP requested")
                item = records[phase + "/" + row["id"]]
                source = h.BASE / (item.get("raw_source") or h.OLD_STEP.name)
                where = step.base.path_for(out, phase, arm, row)
                with h.replay.recorded_transport(out, source, strict=False):
                    if item["query_failed"]:
                        value = full_rag.retain_query_failure(row, plan, out=out)
                    else:
                        try:
                            value = step.check_published(out, row, phase, arm, store, plan, tok, client)
                        except ValueError:
                            if not where.is_file() or phase != "formal":
                                raise
                            value = full_rag.retained_invalid_diagnosis(where, plan)
                        packet = vr.read(where.with_name("reference_packet.json"))["packet"]
                        require(packet["retrieval"]["provided_complete_ids"] == item["ids"], "Step materials changed")
                        verify_delivery(where.parent / "turn_02", item, "step", tok)
                    step.verify_blind_delivery(out, phase, row, arm, store, tok, value)
                    h.replay.confirm_response(out, source, row, phase, value, False)
                if phase == "controls":
                    require(step.base.runtime.healthy_result(value) and value["protocol_audit"]["passed"], "Fixed control failed")
                vr.atomic(out / "progress.json", dict(phase=phase, complete=i, total=len(items)))
        h.judge.comparison(out, plan, tokenizer=tok, client=client)
    with patch.object(h.pilot, "ARM", arm):
        return h.pilot.publish(out)


@contextmanager
def reuse_final(out, arm, plan, records):
    archive = vr.read(h.OLD_FINAL / "plan.json")
    maps = {}
    for phase, batch in rows("final", plan["configuration"]):
        for row in batch:
            item = records[phase + "/" + row["id"]]
            if not item.get("raw_source"):
                continue
            root, = [s for s in sources("final", arm) if s.name == item["raw_source"]]
            parent = vr.read(root / "plan.json")
            for k in ("model", "limits", "fixed_harmony_date", "prompt_profile"):
                require(plan["configuration"][k] == parent["configuration"][k], "Final archive protocol differs")
            local = archive_check(out, "final", phase, row, arm)
            old = archive_check(root, "final", phase, row, arm)
            paired.link_frozen(local, old)
            maps[local] = (old, parent)
    with paired.paired_final_requests(out, h.OLD_FINAL, plan, archive):
        original = final.saved_request

        def saved(folder, messages, limit, validator, current, **kwargs):
            if folder in maps:
                old, parent = maps[folder]
                require(current == plan and folder.resolve() == old.resolve(), "Final reuse path drift")
                return original(old, messages, limit, validator, parent, **kwargs)
            return original(folder, messages, limit, validator, current, **kwargs)

        with patch.object(final, "saved_request", saved):
            yield


def run_final(out, folder, arm, plan, tok, store, records, gpu, port):
    with (patch.multiple(structured, OUT=folder, PORT=port), structured.service(plan, gpu),
          httpx.Client(trust_env=False) as client, reuse_final(out, arm, plan, records),
          patch.object(final, "ARMS", ("pure", arm)), patch.object(final, "stores", lambda _: {"pure": None, arm: store})):
        for pilot in (True, False):
            final.run_checks(out, plan, tok, client, pilot=pilot)
        for phase, batch in rows("final", plan["configuration"]):
            for row in batch:
                item = records[phase + "/" + row["id"]]
                path = archive_check(out, "final", phase, row, arm)
                if item["query_failed"]:
                    require(not path.exists(), "Unexpected CHECK on a failed query")
                    continue
                packet = vr.read(path.parent / "reference_packet.json")
                require(packet["retrieval"]["provided_complete_ids"] == item["ids"], "Final packet changed")
                verify_delivery(path, item, "final", tok)
    results = vr.read(out / "metrics.json")
    require(results["groups"]["pure"] == vr.read(h.OLD_FINAL / "metrics.json")["groups"]["pure"]
            and results["evaluated_questions"] == 467, "Final baseline or denominator changed")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("step", "final"))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    task, arm = args.task, args.arm
    out = h.BASE / f"aligned_{task}_{arm}_1212"
    port = 19431 + ARMS.index(arm) + (3 if task == "final" else 0)
    sig = vr.digest([task, arm, args.stage, args.gpu, vr.sha(Path(__file__)), vr.sha(materials.OUT / "family.json")])

    def action(folder):
        plan = bind(out, task, arm, port)
        tok = h.pilot.tokenizer()
        store_file = out / (materials.NAMES[arm] + ".json")
        cls = step.base.p.TreeMemory if arm == "rule_tree" else step.base.p.FlatMemory
        store = cls(vr.read(store_file))
        with patch.object(step.base.p, "REFERENCE_TOKEN_CAP", plan["configuration"]["limits"]["context_window"]):
            if args.stage == "prepare":
                return preflight(out, task, arm, plan, tok, store)
            frozen = vr.read(out / "delivery_plan.json")
            require(frozen["plan"] == plan["configuration_sha256"], "Unbound delivery preflight")
            run = run_step if task == "step" else run_final
            run(out, folder, arm, plan, tok, store, frozen["records"], args.gpu, port)

    h.runtime.detached(out / "stages" / args.stage, args.attempt, sig, action, args.confirm)


if __name__ == "__main__":
    main()
