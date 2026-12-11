"""Paired 11/27 checker rerun with the published full-reference tree."""

import argparse
from pathlib import Path
from unittest.mock import patch

import httpx

from rule_framework.current_120b_tree import current_catalog
from scripts import run_reference_rag_priority as pilot
from scripts import timed_retrieval_runtime as runtime

paired, replay, judge = pilot.workflow.paired, pilot.replay, pilot.judge
step, final, structured = paired.step, paired.final, paired.structured
vr, require, node = pilot.vr, pilot.require, pilot.workflow.node
ARM = "rule_tree"
BASE = pilot.BASE
OLD_STEP = pilot.HISTORY
OLD_FINAL = BASE / "formal/final_structured"
RELEASE = "7b5b7056cd03ac1e3d7bd8223660cf5242a41386c3ad36d7919b35d744651a98"


def run_step(out, folder, gpu, catalog):
    old = vr.read(OLD_STEP / "plan.json")["configuration"]
    cfg = {k: old[k] for k in replay.CONDITIONS}
    require(
        cfg["online_reference_visible"] is False and len(cfg["sample_ids"]) == 99,
        "Step cohort drift",
    )
    paired.link_frozen(out / "inputs.json", OLD_STEP / "inputs.json")
    paired.link_frozen(out / "catalog.json", catalog)
    cfg.update(
        arms=["pure", ARM],
        prepare_arms=[ARM],
        planned_checks=99,
        human_gold=False,
        inputs_sha256=vr.sha(out / "inputs.json"),
        catalog_sha256=RELEASE,
        parent_step_plan_sha256=paired.STEP_PLAN,
    )
    plan = dict(configuration=cfg, configuration_sha256=vr.digest(cfg))
    final.immutable(out / "plan.json", plan)
    paired.step_prefixes(out, OLD_STEP, plan)
    rows = [r for r in vr.read(out / "inputs.json") if r["id"] in cfg["sample_ids"]]
    require([r["id"] for r in rows] == cfg["sample_ids"], "Different frozen step order")
    mem = step.base.p.TreeMemory(vr.read(catalog))
    tok = pilot.tokenizer()
    with (
        node.service(
            folder,
            gpu,
            out / "STOP",
            plan["configuration_sha256"],
            fixed_date=cfg["fixed_harmony_date"],
        ) as url,
        httpx.Client(trust_env=False) as client,
    ):
        require(url == cfg["api_base"], "Wrong step endpoint")
        with (
            patch.object(replay, "ARM", ARM),
            step.a.configured(out, tok),
            replay.recorded_transport(out, OLD_STEP, strict=False),
            replay.step_check_format.checks(
                out, dict(phase=None, group=None, id=None), None
            ),
        ):
            for phase, items in [("controls", cfg["controls"]), ("formal", rows)]:
                for i, row in enumerate(items, 1):
                    value = step.check_published(
                        out, row, phase, ARM, mem, plan, tok, client
                    )
                    step.verify_blind_delivery(out, phase, row, ARM, mem, tok, value)
                    replay.confirm_response(out, OLD_STEP, row, phase, value, False)
                    if phase == "controls":
                        require(
                            step.base.runtime.healthy_result(value)
                            and value["protocol_audit"]["passed"],
                            "Step pilot failed",
                        )
                    vr.atomic(
                        out / "progress.json",
                        dict(phase=phase, completed=i, total=len(items)),
                    )
        judge.comparison(out, plan, tokenizer=tok, client=client)
    with patch.object(pilot, "ARM", ARM):
        report = pilot.publish(out)
    require(
        report["full_reference"]["coverage"]["evaluated_active_roots"] == 163,
        "Step denominator changed",
    )


def run_final(out, folder, gpu, catalog):
    archive = vr.read(OLD_FINAL / "plan.json")
    require(
        vr.sha(OLD_FINAL / "plan.json") == paired.FINAL_PLAN
        and vr.sha(OLD_FINAL / "offline_replay.json") == paired.FINAL_REPLAY,
        "Final baseline changed",
    )
    old = archive["configuration"]
    cfg = dict(
        old,
        released_files=dict(old["released_files"], catalog=RELEASE),
        material_source=str(catalog.parent),
        parent_final_plan_sha256=paired.FINAL_PLAN,
        evaluated_arms=["pure", ARM],
    )
    cfg["output_formats"] = dict(
        old["output_formats"],
        library_acceptance_sha256=vr.sha(
            catalog.parent.parent / "latest_120b_tree.json"
        ),
    )
    for name, sha in cfg["released_files"].items():
        src = catalog if name == "catalog" else OLD_FINAL / (name + ".json")
        require(vr.sha(src) == sha, "Final input drift: " + name)
        paired.link_frozen(out / (name + ".json"), src)
    plan = dict(configuration=cfg, configuration_sha256=vr.digest(cfg))
    final.immutable(out / "plan.json", plan)
    require(
        final.verify(out) == plan
        and not cfg["online_reference_visible"]
        and len(cfg["eligible_ids"]) == 467,
        "Final cohort drift",
    )
    mem = {ARM: step.base.p.TreeMemory(vr.read(catalog)), "pure": None}
    tok = pilot.tokenizer()
    with (
        patch.object(structured, "OUT", folder),
        structured.service(plan, gpu),
        httpx.Client(trust_env=False) as client,
        paired.paired_final_requests(out, OLD_FINAL, plan, archive),
        patch.object(final, "ARMS", ("pure", ARM)),
        patch.object(final, "stores", lambda _: mem),
    ):
        for is_pilot in (True, False):
            final.run_checks(out, plan, tok, client, pilot=is_pilot)
    new = vr.read(out / "metrics.json")
    old_metrics = vr.read(OLD_FINAL / "metrics.json")
    require(
        new["groups"]["pure"] == old_metrics["groups"]["pure"], "Pure results changed"
    )
    final.immutable(
        out / "paired_comparison.json",
        dict(
            new=new["groups"][ARM]["original_binary_view"],
            pure=new["groups"]["pure"]["original_binary_view"],
            label_only=old_metrics["groups"][ARM]["original_binary_view"],
            scored=new["evaluated_questions"],
            catalog_sha256=RELEASE,
        ),
    )


def publish_comparison(out, task):
    """Bind compact, tree-specific results to their source receipts."""
    archived = vr.read(out / "paired_comparison.json")
    result = dict(
        catalog_sha256=RELEASE, source_sha256=vr.sha(out / "paired_comparison.json")
    )
    if task == "step":
        replayed = pilot.amended.replay_step(out)
        previous = pilot.amended.replay_step(OLD_STEP)
        require(
            replayed == archived["full_reference"]
            and previous["scores"][ARM] == archived["label_only_rag"]
            and replayed["scores"]["pure"] == archived["pure"],
            "Different frozen step receipt",
        )
        result.update(
            questions=99,
            coverage=replayed["coverage"],
            accepted=replayed["accepted"],
            full_reference_tree=replayed["scores"][ARM],
            label_only_tree=previous["scores"][ARM],
            pure=archived["pure"],
            vs_pure=archived["comparisons"]["pure"],
            vs_label_only=archived["comparisons"][ARM],
        )
    else:
        from scripts import score_final_exam_reference as paired_score

        config = vr.read(out / "plan.json")["configuration"]
        ids = config["eligible_ids"]
        gold = vr.read(out / "labels_private.json")
        labels = [gold[sid]["verdict"] for sid in ids]

        def terms(root, arm):
            values = []
            for sid, label in zip(ids, labels, strict=True):
                row = vr.read(
                    root / "formal" / arm / vr.digest(sid)[:24] / "result.json"
                )
                verdict = (
                    row["value"]["verdict"] if row["status"] == "complete" else None
                )
                values.append(paired_score.f1_terms(label, verdict))
            return values

        new = terms(out, ARM)
        result.update(
            questions=len(ids),
            pure=archived["pure"],
            label_only_tree=archived["label_only"],
            full_reference_tree=archived["new"],
        )
        for arm, name, field in [
            ("pure", "vs_pure", "pure"),
            (ARM, "vs_label_only", "label_only"),
        ]:
            old = terms(OLD_FINAL, arm)
            stats = paired_score.exact_swap(old, new)
            stats["paired_bootstrap_ci95_pp"] = paired_score.bootstrap(labels, old, new)
            require(
                abs(
                    stats["delta_f1_pp"]
                    - 100 * (archived["new"]["f1"] - archived[field]["f1"])
                )
                < 1e-10,
                "Paired and frozen binary F1 disagree",
            )
            result[name] = stats
    final.immutable(out / "tree_comparison.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("step", "final"))
    parser.add_argument("gpu", type=int)
    parser.add_argument("attempt", type=int)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--publish-only", action="store_true")
    args = parser.parse_args()
    out = BASE / ("published_tree_" + args.task + "_1211")
    catalog = current_catalog()
    require(vr.sha(catalog) == RELEASE, "Different current release")
    sig = vr.digest(
        [
            args.task,
            RELEASE,
            vr.sha(Path(__file__)),
            paired.STEP_PLAN,
            paired.FINAL_PLAN,
        ]
    )
    if args.publish_only:
        runtime.detached(
            out / "publish",
            args.attempt,
            sig,
            lambda _: publish_comparison(out, args.task),
            args.confirm,
        )
        return
    action = run_step if args.task == "step" else run_final
    runtime.detached(
        out,
        args.attempt,
        sig,
        lambda folder: action(out, folder, args.gpu, catalog),
        args.confirm,
    )


if __name__ == "__main__":
    main()
