"""Run both aligned historical tests on one idle GPU, using the same detached supervisor."""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

from scripts import run_aligned_historical_checkers as run

h, vr, require = run.h, run.vr, run.require
original_schema_failure = run.full_rag.retained_invalid_diagnosis


def retain_failed_check(path, plan):
    value = vr.read(path)
    reason = "ValueError: Unregistered actual Harmony recipient"
    if value.get("failure_reason") != reason:
        return original_schema_failure(path, plan)
    run.step.base.runtime.audit_result(value)
    state = vr.read(path.with_name("state.json"))
    pending = state["pending"]
    directory = Path(pending["request_path"]).parent
    require(directory.parent == path.parent and directory.name in ("turn_02", "turn_03")
            and value["status"] == "failed" and value["diagnostics"] == []
            and value["configuration_sha256"] == state["configuration_sha256"] == plan["configuration_sha256"]
            and value["id"] == state["sample_id"], "Unbound failed CHECK")
    request, raw, response = (vr.read(directory/n) for n in ("request.json","response.sse","response.json"))
    body = request["request"]
    files = {n:vr.sha(directory/n) for n in ("request.json","response.sse","response.json")}
    require(request["request_sha256"] == run.step.base.r.sha256_value(body) and not body.get("tools")
            and pending["max_tokens"] == body["max_tokens"] and raw["model"] == body["model"] == run.step.base.r.EXPECTED_MODEL
            and response["http_status"] == 200 and response.get("error") == reason
            and response["raw_sse_sha256"] == files["response.sse"] and response["usage"] == raw["usage"]
            and raw["choices"][0]["finish_reason"] in ("stop", "tool_calls"), "Unverified decoder rejection")
    ids = vr.read(path.with_name("reference_packet.json"))["packet"]["retrieval"]["provided_complete_ids"]
    with h.replay.step_check_format.label_decoder(ids):
        try:
            run.step.a.historical_transport().decode_response(raw,model=body["model"],
                max_tokens=body["max_tokens"],native_tools=body.get("tools"))
        except ValueError as exc:
            require("ValueError: "+str(exc)==reason,"Original decoder failure did not reproduce")
        else:
            raise ValueError("A valid published diagnosis cannot be discarded")
    run.save(path.with_name("failed_format_receipt.json"),dict(result=vr.sha(path), files=files,
             reason=reason,usage=raw["usage"],publication_count=0,additional_calls=0))
    return value


def wait_for(predicate, stop, progress, state):
    while not predicate():
        require(not stop.exists(), "STOP requested")
        vr.atomic(progress, dict(state=state, unix=time.time()))
        time.sleep(30)


def work(folder, root, arm, gpu):
    stop, progress = root / "STOP", root / "progress.json"
    if arm == "flat_skills":
        material = run.materials.base / "aligned_libraries_1212"
        wait_for(lambda: (material / "acceptance.json").is_file(), stop, progress, "waiting_for_full_skill_library")
        run.materials.skills()
    for task in ("step", "final"):
        out = h.BASE / f"aligned_{task}_{arm}_1212"
        port = 19431 + run.ARMS.index(arm) + (3 if task == "final" else 0)
        plan = run.bind(out, task, arm, port)
        stage = folder / task
        stage.mkdir(exist_ok=True)
        store_file = out / (run.materials.NAMES[arm] + ".json")
        cls = run.step.base.p.TreeMemory if arm == "rule_tree" else run.step.base.p.FlatMemory
        store, tok = cls(vr.read(store_file)), h.pilot.tokenizer()
        destination = out / "alignment_result.json"
        result_name = "paired_comparison.json" if task == "step" else "metrics.json"
        with (run.final.base.r.run_lock(out / "inference.lock"), patch.object(run.full_rag,"retained_invalid_diagnosis",retain_failed_check),
              patch.object(run.step.base.p, "REFERENCE_TOKEN_CAP", plan["configuration"]["limits"]["context_window"])):
            if destination.is_file():
                released = vr.read(destination)
                require(released["result"] == vr.sha(out / result_name)
                        and released["plan"] == vr.sha(out / "plan.json"), "Released result drift")
                continue
            if not (out / "delivery_plan.json").is_file():
                if arm == "flat_skills":
                    run.preflight(out, task, arm, plan, tok, store)
                else:
                    def prepared():
                        exit_file = out / "stages/prepare/attempts/1/exit.json"
                        if exit_file.exists():
                            require(vr.read(exit_file)["code"] == 0, "Frozen preflight failed")
                        return (out / "delivery_plan.json").exists()
                    wait_for(prepared, stop, progress, "waiting_for_" + task + "_delivery_plan")
            frozen = vr.read(out / "delivery_plan.json")
            require(frozen["plan"] == plan["configuration_sha256"], "Different delivery plan")

            def idle():
                snap = h.node.host.resources()
                card = [r for r in snap["gpus"] if int(r[0]) == gpu]
                require(len(card) == 1 and snap["disk_free_bytes"] > 10**10, "Missing card or disk space")
                return h.node.host.idle_card(dict(snap, gpus=card))

            while True:
                wait_for(idle, stop, progress, f"waiting_for_idle_gpu_{gpu}_{task}")
                vr.atomic(progress, dict(state="running", task=task, arm=arm, gpu=gpu, unix=time.time()))
                try:
                    (run.run_step if task == "step" else run.run_final)(
                        out, stage, arm, plan, tok, store, frozen["records"], gpu, port)
                    break
                except RuntimeError as exc:
                    if str(exc) != "Another runner holds the experiment lock" or (stage / "deployment.json").exists():
                        raise
                    vr.atomic(progress, dict(state="waiting_for_service_lock", task=task, gpu=gpu, unix=time.time()))
                    time.sleep(30)
            run.save(destination, dict(plan=vr.sha(out / "plan.json"), delivery=vr.sha(out / "delivery_plan.json"),
                     result=vr.sha(out / result_name), runner=vr.sha(Path(run.__file__)), supervisor=vr.sha(Path(__file__)),
                     questions=99 if task == "step" else 467, arm=arm))
    vr.atomic(progress, dict(state="complete", unix=time.time()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=run.ARMS)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    root = run.materials.OUT / ("queue_" + args.arm)
    sig = vr.digest([args.arm, args.gpu, vr.sha(root.parent / "family.json"),
                     vr.sha(Path(__file__)), vr.sha(Path(run.__file__))])
    h.runtime.detached(root, args.attempt, sig, lambda folder: work(folder, root, args.arm, args.gpu), args.confirm)
