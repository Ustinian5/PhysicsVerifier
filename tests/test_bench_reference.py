"""Synthetic papers exercise the new offline path without any model or private rollouts."""
from copy import deepcopy
import json

import pytest

from rule_framework import bench_reference as ref, verified_resume as vr
from scripts import bench_annotation as annotation, prepare_bench_references as source


@pytest.fixture
def case():
    row = dict(id="frozen", question="Find\n speed", context="", prediction="I multiply distance by time.")
    point = dict(desc="Use distance divided by time.", pt=1.0)
    sample = dict(index=22, label=["5", ""], prompt="SECRET", response="SECRET", reward={"acc": "SECRET"},
                  metadata=dict(id="1-ii", question="Find speed", context="Straight road.",
                                marking=[point, dict(point)], answer_type=["Number", "Text"], unit=["m/s"],
                                unrelated="SECRET"))
    loc = dict(rollout_id=1, sample_position=1, sample_index=22)
    other = dict(sample, index=21, metadata=dict(sample["metadata"], context="Wrong background."))
    batch = dict(rollout_id=1, samples=[other, sample])
    req = {"frozen": (loc, ref.source_key(row["question"]), sample["label"])}
    return row, batch, req


def bound(case):
    row, batch, req = case
    return row, source.collect([batch], {"frozen": row}, req)["frozen"]


def test_exact_position_with_duplicate_stem_and_unaligned_metadata(case):
    row, binding = bound(case)
    data = ref.verified_source(row, binding)
    assert data["context"] == "Straight road." and data["question"] == "Find speed"
    assert data["id"] == "1-ii" and data["unit"] == ["m/s"] and len(data["marking"]) == 2
    assert binding["flags"] == dict(blank_labels=[2], repeated_descriptions=True, unit_count_differs=True,
                                    answer_type_count_differs=False)
    assert "SECRET" not in str(binding)
    assert ref.public(dict(row, grading=binding, previous_grade="SECRET")) == row
    assert ref.public(row)["context"] == ""
    with pytest.raises(ValueError):
        ref.verified_source(dict(row, prediction="Other"), binding)
    data["context"] = "Changed after binding"
    with pytest.raises(ValueError):
        ref.verified_source(row, binding)


@pytest.mark.parametrize("change", ["rollout", "index", "position", "label", "stem", "nested", "points"])
def test_bad_location_or_reference_is_not_recovered_by_guessing(case, change):
    row, batch, req = case
    sample = batch["samples"][1]
    if change == "rollout":
        batch["rollout_id"] += 1
    if change == "index":
        sample["index"] -= 1
    if change == "position":
        req["frozen"][0]["sample_position"] = 0
    if change == "label":
        sample["label"] = ["6"]
    if change == "stem":
        row["question"] = "Find distance"
    if change == "nested":
        sample["metadata"]["marking"][0]["reward"] = 0
    if change == "points":
        sample["metadata"]["marking"][0]["pt"] = float("nan")
    with pytest.raises(ValueError):
        bound(case)


def test_unit_missing_and_blank_are_distinct(case):
    fields = case[1]["samples"][1]["metadata"]
    fields["unit"] = [""]
    assert bound(case)[1]["source"]["unit"] == [""]
    del fields["unit"]
    assert "unit" not in bound(case)[1]["source"]


def test_publication_refuses_to_overwrite_a_different_release(case, tmp_path):
    row, binding = bound(case)
    files = {"public.json": [row], "references_private.json": [binding]}
    report = dict(version=ref.VERSION, content_sha256={k: vr.digest(v) for k, v in files.items()})
    out = tmp_path/"v2"
    source.build(out, files, report)
    source.build(out, files, report)
    vr.atomic(out/"public.json", [])
    with pytest.raises(ValueError):
        source.build(out, files, report)
    assert vr.read(out/"public.json") == []


def example(task="step"):
    if task == "step":
        error = dict(root_id="E1", claim="Product used for speed", reason="Length times time is not speed",
                     correct_relation="v = d/t", quote="I multiply distance by time.", category="physics",
                     premises="constant speed", depends_on=[], status="confirmed")
        result = dict(assessment="errors_found", coverage_notes="All steps", errors=[error],
                      uncertain_scopes=[], decisions=[])
        target = "E1"
    else:
        result = dict(question_status="complete", reference_status="consistent", verdict="incorrect",
                      student_final_answer="", condition_check="speed required", reference_check="distance/time",
                      answer_check="No final value")
        target = "verdict"
    claim = dict(claim="Speed is a quotient", basis="marking", sources=["M1"], reason="Definition")
    criteria = dict(M1=dict(status="applies", reason="Speed law"),
                    M2=dict(status="not_applicable", reason="Repeated criterion"))
    return dict(result=result, criteria=criteria, support={target: [claim]})


@pytest.mark.parametrize("task", ["step", "final_answer"])
def test_bound_messages_and_independent_passes(case, task):
    row, binding = bound(case)
    prev = {}
    for name in ("initial", "blind"):
        messages = annotation.packet(task, row, binding, name)["messages"]
        body = json.loads(messages[1]["content"])
        assert "SECRET" not in str(messages)
        assert body["student_solution"] == row["prediction"]
        assert body["exam_reference"] == binding["source"]
        assert body["visible_problem"]["context"] == "" and body["previous_annotations"] == {}
        prev[name] = annotation.receipt(task, row, binding, name, {}, messages, example(task))
        with pytest.raises(ValueError):
            annotation.receipt(task, row, binding, name, {}, messages[:1], example(task))
    review = annotation.packet(task, row, binding, "review", prev)["messages"]
    assert set(json.loads(review[1]["content"])["previous_annotations"]) == {"initial", "blind"}
    reviewed = example(task)
    if task == "step":
        reviewed["result"]["decisions"] = [
            dict(source=name + ":E1", action="retain", reason="Wrong units.") for name in prev]
    receipt = annotation.receipt(task, row, binding, "review", prev, review, reviewed)
    request = annotation.packet(task, row, binding, "final", {"review": receipt})
    assert set(json.loads(request["messages"][1]["content"])["previous_annotations"]) == {"review"}
    with pytest.raises(ValueError):
        annotation.packet(task, row, binding, "blind", prev)
    prev["blind"]["request_sha256"] = prev["initial"]["request_sha256"]
    with pytest.raises(ValueError, match="different prompt"):
        annotation.packet(task, row, binding, "review", prev)
    prev["blind"]["paper"] = "different"
    with pytest.raises(ValueError, match="unrelated prior"):
        annotation.packet(task, row, binding, "review", prev)


@pytest.mark.parametrize("basis,ids", [("marking", ["M3"]), ("marking", ["A1"]), ("answer", ["A2"]),
                                        ("marking", ["M2"]), ("conflict", ["A1"]), ("missing", [])])
def test_invalid_provenance(case, basis, ids):
    row, binding = bound(case)
    value = example()
    value["support"]["E1"][0].update(basis=basis, sources=ids)
    with pytest.raises(ValueError):
        annotation.receipt("step", row, binding, "initial", {}, annotation.packet("step", row, binding)["messages"],
                           value)


def test_cannot_skip_a_criterion_misquote_or_ignore_a_conflict(case):
    row, binding = bound(case)
    messages = annotation.packet("step", row, binding)["messages"]
    missing, unsupported, conflict = (deepcopy(example()) for _ in range(3))
    del missing["criteria"]["M2"]
    unsupported["result"]["errors"][0]["quote"] = "Different claim"
    conflict["criteria"]["M2"]["status"] = "conflict"
    for value in (missing, unsupported, conflict):
        with pytest.raises(ValueError):
            annotation.receipt("step", row, binding, "initial", {}, messages, value)


def test_final_conflict_requires_uncertainty(case):
    row, binding = bound(case)
    messages = annotation.packet("final_answer", row, binding)["messages"]
    value = example("final_answer")
    value["criteria"]["M2"].update(status="conflict", reason="Reference and problem disagree")
    with pytest.raises(ValueError, match="Unreported source conflict"):
        annotation.receipt("final_answer", row, binding, "initial", {}, messages, value)
    value["result"].update(verdict="uncertain", reference_status="conflicting")
    value["support"]["verdict"][0].update(basis="conflict", sources=["M2", "A1"])
    annotation.receipt("final_answer", row, binding, "initial", {}, messages, value)
