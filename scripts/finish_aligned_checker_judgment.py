"""Finish the frozen one-pass line judge on its registered endpoint and resume the final cohort."""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

import httpx

from scripts import queue_aligned_historical_checks as queue

run, h, vr, require = queue.run, queue.h, queue.vr, queue.require


def verified_checks(out, arm, plan, tok):
    cfg = plan["configuration"]
    ack = vr.read(out / "delivery_plan.json")
    require(ack["plan"] == plan["configuration_sha256"] and
            vr.read(out / "progress.json") == dict(phase="formal", complete=99, total=99),
            "The original checker did not finish its complete-delivery audit")
    name = run.materials.NAMES[arm]
    cls = run.step.base.p.TreeMemory if arm == "rule_tree" else run.step.base.p.FlatMemory
    store = cls(vr.read(out / (name + ".json")))
    receipts = {}
    for phase, rows in run.rows("step", cfg):
        for row in rows:
            key = phase + "/" + row["id"]
            item = ack["records"][key]
            where = run.step.base.path_for(out, phase, arm, row)
            value = vr.read(where)
            require(value["id"] == row["id"] and value["configuration_sha256"] == plan["configuration_sha256"],
                    "Unbound checker output")
            run.step.base.runtime.audit_result(value)
            run.step.verify_blind_delivery(out, phase, row, arm, store, tok, value)
            if item["query_failed"]:
                require(value.get("failure_stage") == "prepare" and value["diagnostics"] == [], key)
            else:
                packet = vr.read(where.with_name("reference_packet.json"))["packet"]
                require(packet["retrieval"]["provided_complete_ids"] == item["ids"], key)
                run.verify_delivery(where.parent / "turn_02", item, "step", tok)
            receipts[key] = vr.sha(where)
    require(set(receipts) == set(ack["records"]), "Incomplete original checker panel")
    return receipts


def finish_step(folder, root, out, arm, gpu):
    shared = h.BASE / "step_judge_lines"
    plan = vr.read(out / "plan.json")
    tok = h.pilot.tokenizer()
    raw = verified_checks(out, arm, plan, tok)
    cfg = plan["configuration"]
    endpoint = "http://127.0.0.1:18083/v1"
    require(h.node.host.PORT == 18083 and vr.read(shared / "protocol.json") == h.judge.contract(),
            "Original line-judge contract changed")
    pure = h.pilot.workflow.release.frozen_pure(shared)
    data = h.judge.publication(Path(cfg["reuse_pure"]), out, plan)
    dest = out / "step_judge_first_pass"
    _, _, jobs = h.judge.bind(dest, data, shared)
    missing = [key for key in jobs if not (shared / "judgments" / key / "result.json").is_file()]
    run.save(folder / "grading_input.json", dict(plan=vr.sha(out / "plan.json"), checker_outputs=raw,
             original_pure=vr.sha(shared / "pure/first_pass.json"), endpoint=endpoint))
    if missing:
        judge_dir = folder / "judge"
        judge_dir.mkdir(exist_ok=True)
        while True:
            require(not (root / "STOP").exists(), "STOP requested")
            snapshot = h.node.host.resources()
            card = [g for g in snapshot["gpus"] if int(g[0]) == gpu]
            require(len(card) == 1 and snapshot["disk_free_bytes"] > 10**10, "Missing GPU or space")
            if h.node.host.idle_card(dict(snapshot, gpus=card)) and not h.node.host.sockets(["-Hltn"]):
                try:
                    with (run.final.base.r.run_lock(shared / "judgments.lock"),
                          run.pool.replica_service(judge_dir, gpu, 18083, root / "STOP",
                                                   plan["configuration_sha256"], cfg["fixed_harmony_date"]) as url,
                          httpx.Client(trust_env=False) as client):
                        require(url == endpoint, "Different line-judge endpoint")
                        report = h.judge.evaluate(dest, data, shared, endpoint=endpoint, tokenizer=tok, client=client)
                    break
                except RuntimeError as exc:
                    if str(exc) != "Another runner holds the experiment lock" or (judge_dir / "deployment.json").exists():
                        raise
            vr.atomic(root / "progress.json", dict(state="waiting_for_registered_judge", gpu=gpu, missing=len(missing)))
            time.sleep(30)
    else:
        report = h.judge.evaluate(dest, data, shared, endpoint=endpoint)
    require(all(report[key]["pure"] == pure[key]["pure"] for key in ("first_pass", "provisional_scores")),
            "Original pure comparison changed")
    with patch.object(h.pilot, "ARM", arm):
        h.pilot.publish(out)
    run.save(out / "alignment_result.json", dict(plan=vr.sha(out / "plan.json"), delivery=vr.sha(out / "delivery_plan.json"),
             result=vr.sha(out / "paired_comparison.json"), runner=vr.sha(Path(run.__file__)),
             supervisor=vr.sha(Path(__file__)), binding=vr.sha(folder / "grading_input.json"), questions=99, arm=arm))


def finish(folder, root, arm, gpu, previous):
    old_exit = root / "attempts" / str(previous) / "exit.json"
    queue.wait_for(old_exit.is_file, root / "STOP", folder / "progress.json", "waiting_for_original_checks")
    with run.final.base.r.run_lock(root / "active.lock"):
        out = h.BASE / f"aligned_step_{arm}_1212"
        if not (out / "alignment_result.json").is_file():
            failure = vr.read(old_exit)
            expected = "Refusing to overwrite frozen evidence: " + str(h.BASE / "step_pure/step_judge/judge_plan.json")
            require(failure.get("code") == 1 and failure.get("error") == expected, "Different checker interruption")
            with run.final.base.r.run_lock(out / "inference.lock"):
                finish_step(folder, root, out, arm, gpu)
        queue.work(folder, root, arm, gpu)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=run.ARMS)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--previous", type=int, required=True)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    root = run.materials.OUT / ("queue_" + args.arm)
    sig = vr.digest([vr.sha(Path(__file__)), vr.sha(Path(queue.__file__)), args.arm, args.gpu, args.previous,
                     vr.sha(root / "attempts" / str(args.previous) / "disconnect_acceptance.json")])
    h.runtime.detached(root / "registered_judge", args.attempt, sig,
                       lambda f: finish(f, root, args.arm, args.gpu, args.previous), args.confirm)
