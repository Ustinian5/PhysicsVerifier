"""Score all 467 saved final checks and verify their complete materials against the delivery plan."""
import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import queue_aligned_historical_checks as queue

run, h, vr, require = queue.run, queue.h, queue.vr, queue.require


def release(out, arm, stage):
    # The historical contract names the original 8K packer. The dated plan
    # overrides its material budget. Validate both before reading any verdicts.
    plan = run.final.verify(out)
    cfg = plan["configuration"]
    records = vr.read(out / "delivery_plan.json")
    require(records["plan"] == plan["configuration_sha256"] and cfg["reference_token_cap"] is None
            and cfg["contract"]["reference_token_cap"] == 8192 and not cfg["online_reference_visible"]
            and vr.sha(h.OLD_FINAL / "plan.json") == cfg["history_plan"] == h.paired.FINAL_PLAN
            and cfg["limits"] == vr.read(h.OLD_FINAL / "plan.json")["configuration"]["limits"],
            "Unbound full-delivery override or changed baseline")
    progress = vr.read(out / "execution_status.json")
    require(progress.get("state") == "completed" or
            (progress["state"] == "formal" and progress["completed_questions"] == progress["planned_questions"] == 467),
            "The formal cohort is incomplete")
    tok = h.pilot.tokenizer()
    checked = {}
    for phase, rows in run.rows("final", cfg):
        for row in rows:
            key = phase + "/" + row["id"]
            item = records["records"][key]
            folder = run.archive_check(out, "final", phase, row, arm)
            if item["query_failed"]:
                require(not folder.exists(), "Unexpected CHECK after a failed PREPARE")
                continue
            packet = vr.read(folder.parent / "reference_packet.json")
            retrieval = packet["retrieval"]
            require(not retrieval["omitted"] and [r["id"] for r in retrieval["ranked"]] ==
                    retrieval["provided_complete_ids"] == item["ids"] and len(item["ids"]) <= 6,
                    "Full-delivery retrieval differs from the frozen plan")
            run.verify_delivery(folder, item, "final", tok)
            checked[key] = vr.sha(folder / "request.json")
    with run.reuse_final(out, arm, plan, records["records"]), patch.object(run.final, "ARMS", ("pure", arm)):
        run.final.score(out)
    result = vr.read(out / "metrics.json")
    require(result["evaluated_questions"] == 467 and
            result["groups"]["pure"] == vr.read(h.OLD_FINAL / "metrics.json")["groups"]["pure"],
            "The published pure control changed")
    run.save(stage / "replay.json", dict(parent=cfg["history_plan"], original_contract=cfg["contract"],
             effective_contract=dict(cfg["contract"], reference_token_cap=None),
             full_item_budget=6, context_window=cfg["limits"]["context_window"], requests=checked,
             recorded_after_inference=True, calls_for_scoring=0))
    run.save(out / "alignment_result.json", dict(plan=vr.sha(out / "plan.json"),
             delivery=vr.sha(out / "delivery_plan.json"), result=vr.sha(out / "metrics.json"),
             runner=vr.sha(Path(run.__file__)), supervisor=vr.sha(Path(__file__)),
             replay=vr.sha(stage / "replay.json"), questions=467, arm=arm))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=run.ARMS)
    p.add_argument("--previous", type=int, default=1)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    root = run.materials.OUT / ("queue_" + args.arm)
    previous = root / "registered_judge/attempts" / str(args.previous)
    out = h.BASE / f"aligned_final_{args.arm}_1212"
    sig = vr.digest([vr.sha(Path(__file__)), args.arm, vr.sha(previous / "disconnect_acceptance.json"),
                     vr.sha(root.parent / "family.json")])

    def work(folder):
        old_exit = previous / "exit.json"
        queue.wait_for(old_exit.is_file, root / "STOP", folder / "progress.json", "waiting_for_all_final_outputs")
        require(vr.read(old_exit) == dict(code=1, error="Blind final-answer protocol drift"),
                "Different scoring interruption")
        with run.final.base.r.run_lock(out / "inference.lock"):
            release(out, args.arm, folder)
        vr.atomic(root / "progress.json", dict(state="complete", final=vr.sha(out / "alignment_result.json")))

    h.runtime.detached(root / "final_release", args.attempt, sig, work, args.confirm)
