"""Isolate the contribution of the original historical audits on the matched target-bound trial."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

from scripts import run_target_bound_case_trial as parent

SOURCE = parent.OUT
OUT = SOURCE.with_name("audit_only")
SPEC = parent.SPEC.with_name("historical_audit_delivery.json")
CODE = (*parent.CODE, Path(__file__), SPEC)
read, sha, require, freeze = parent.read, parent.sha, parent.require, parent.freeze
full_inputs, full_messages = parent.inputs, parent.messages
original_check, original_controls = parent.check, parent.confirm_controls
original_binding = parent.cross.binding_audit


def inputs(spec):
    groups = full_inputs(spec)
    rows, banks, routes = groups["controls"]
    extra = read(SPEC)["additional_controls"]
    require(not set(rows).intersection(extra), "Control identifiers overlap")
    groups["controls"] = (dict(rows, **extra), banks,
                          dict(routes, **{sid:dict(source=e["source"]) for sid,e in extra.items()}))
    return groups


def messages(row, case):
    return full_messages(row, None if case is None else {"historical_review":case["historical_review"]})


def check(job):
    # Spawned checker processes reopen the destination independently of the coordinator.
    with patch.object(parent, "OUT", OUT):
        return original_check(job)


def confirm_controls(records, rows):
    original_controls(records, rows)
    original_controls({"cart":records["isothermal"], "circuit":records["preimpact"]},
                      {"cart":rows["isothermal"], "circuit":rows["preimpact"]})


def binding_audit(publication):
    # The quote-attribution comparator must see exactly the same historical fields as the reader.
    def visible(path):
        value = read(path)
        if path == OUT / "banks.json":
            return {s:{arm:dict(case, question="", original_student_solution="")
                       for arm,case in by_arm.items()} for s,by_arm in value.items()}
        return value
    with patch.object(parent.cross,"read",visible):
        return original_binding(publication)


def prepare():
    spec = read(SPEC)
    require(sha(SOURCE/"plan.json") == spec["parent_plan_sha256"]
            and read(SOURCE/"verification.json")["offline_replay"], "Missing replay of the original reader")
    parent.prepare()
    plan, prior = read(OUT/"plan.json"), read(SOURCE/"plan.json")
    require(plan["public"] == prior["public"] and plan["inputs"] == prior["inputs"]
            and plan["order"] == prior["order"] and plan["judge"] == prior["judge"]
            and plan["prompt"] == prior["prompt"] and plan["max_tokens"] == prior["max_tokens"],
            "Confounded audit-only comparison")
    for stage, dataset in inputs(read(parent.SPEC)).items():
        rows,banks,routes = dataset
        for sid,row in rows.items():
            for arm in parent.trial.ARMS:
                case = None if arm == "pure" else banks[routes[sid]["source"]][arm]
                full, reduced = full_messages(row,case), messages(row,case)
                require(full[0] == reduced[0] and full[-1] == reduced[-1], "Task or target changed")
                if arm != "pure":
                    continue
                require(full == reduced, "Pure request changed")
                if f"{stage}/{sid}/{arm}" in prior["budgets"]:
                    require(plan["budgets"][f"{stage}/{sid}/{arm}"] == prior["budgets"][f"{stage}/{sid}/{arm}"],
                            "Original pure request differs")
                    parent.original.link(OUT/stage/arm/sid, SOURCE/stage/arm/sid)


def verify_reuse():
    current, previous = read(OUT/"publication.json"), read(SOURCE/"publication.json")
    receipts = {}
    for sid, arms in current.items():
        require(arms["pure"] == previous[sid]["pure"] and (OUT/"checks/pure"/sid).is_symlink(),
                "Pure result was resampled or changed")
        receipts[sid] = {}
        for arm in parent.trial.ARMS:
            path = OUT/"checks"/arm/sid
            actual = read(path/"request.json")["request"]
            source = read(SOURCE/"checks"/arm/sid/"request.json")["request"]
            require(dict(actual,messages=[]) == dict(source,messages=[]) and
                    actual["messages"][0] == source["messages"][0] and
                    actual["messages"][-1] == source["messages"][-1], "Real prompt, target or options changed")
            if arm != "pure":
                whole = json.loads(source["messages"][1]["content"])["historical_library_case"]
                reduced = json.loads(actual["messages"][1]["content"])["historical_library_case"]
                require(reduced == {"historical_review":whole["historical_review"]} and not path.is_symlink(),
                        "Material check was reused or its audit was edited")
            receipts[sid][arm] = arms[arm]["raw"]
    freeze(OUT/"delivery_receipt.json", dict(checks=receipts,pure_reused=20,fresh_material_checks=40,
           controls=12,independent_control_requests=10,material="complete original anonymous audit",
           source_verification=sha(SOURCE/"verification.json"),replay=sha(OUT/"verification.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare","confirm","run","verify"))
    action = cli.parse_args().action
    parent.study.t.node.node()
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(parent, OUT=OUT,CODE=CODE,inputs=inputs,messages=messages,
                                           check=check,confirm_controls=confirm_controls))
        stack.enter_context(patch.object(parent.cross,"binding_audit",binding_audit))
        if action == "prepare":
            prepare()
        elif action == "confirm":
            parent.study.t.p.final.confirm(OUT,sha(OUT/"plan.json"))
        else:
            parent.run(action == "run")
            if action == "verify":
                verify_reuse()
