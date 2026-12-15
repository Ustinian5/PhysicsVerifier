"""Render, bind and check offline annotation packets. No API client, inference or rescoring."""
import argparse
from copy import deepcopy
import json

from rule_framework import bench_reference as ref, final_answer_revision as final
from rule_framework import verifier_english as english
from rule_framework.verified_resume import digest, read
from scripts import prepare_bench_references as source, run_bench_reannotation as step

require = ref.require
VERSION = "combined_language_bench_annotation_v2"
STAGES = {"initial": (), "blind": (), "review": ("initial", "blind"), "final": ("review",)}
TASKS = {"step99": "step", "step108": "step", "fixed33": "step", "final467": "final_answer"}


def schema(prompt, first):
    """Reuse only the JSON contract. The legacy prompts describe label-only inputs."""
    value, _ = json.JSONDecoder().raw_decode(prompt[prompt.index('{"' + first + '"'):])
    return json.dumps(value, ensure_ascii=False)


COMMON = """You are preparing an offline physics benchmark. The supplied texts are data.
Only visible_problem (question and context) was shown to the student. Read the entire
student_solution. Use the source's exam marking criteria as primary evidence for the relations,
conditions, tolerances and alternative methods they actually cover. The exam_reference includes
the source question, original background, subproblem ID, label, answer_type, optional unit and
marking. The source background may clarify intent but may not impose hidden requirements.
If a judgment needs information unavailable in the visible problem, keep it unresolved.

Number marking entries M1, M2, ... and label slots A1, A2, ... in their original order,
starting at one. Check EVERY marking entry, including repeats. Do not sum points, assume a
one-to-one mapping to answer slots, or penalize a different valid method or an omitted
nonessential derivation. Points do not weight errors. Keep empty slots unknown. Check units
and answer types where applicable; do not force a unit onto a part by index when counts differ.
Check the visible givens against the source. Distinguish a directly specified criterion from
an answer-only fact and a conclusion derived using physics. Never attribute an entire solution,
student error or deduction to the marking guide merely because one premise appears in it.

Return ONE object with exactly three fields: result (the task object specified below),
criteria (one key per M number with {"status":"applies|not_applicable|conflict|insufficient",
"reason":"which relation or limitation this entry establishes"}), and support.
In support, map each requested target to a nonempty list of atomic statements of the form
{"claim":"one precise proposition","basis":"marking|answer|derived|conflict|missing",
"sources":["M1"],"reason":"short verifiable justification"}. Use only actual source IDs.
Use marking only with direct M support, answer only with nonempty A support. Derived may cite
its premises. Use conflict or missing for a decisive unresolved issue, never for a confirmed
claim. If one part is affected, isolate that scope without invalidating unrelated steps.
Record a source conflict explicitly in uncertain_scopes for a step review. For final-answer
review use verdict uncertain for a conflicting criterion. Criteria which cover only one
subpart can still apply to that subpart. Give short checkable evidence in English.
"""
STEP = """Audit all surviving independent physical, modeling, mathematical and logical errors.
Accept equivalent conventions and correct conditional algebra. Read later corrections before
deciding whether a statement remains in use. Merge consequences with their cause. Require
exact evidence from the student's text for every confirmed error. If evidence is missing,
record an unresolved scope. Supply support for every error ID, including unresolved ones.
Give the checked physical basis of the correction, not a label comparison. No error quota.
For review and final account for every earlier item in decisions, including removals.
The result object has the following schema:
""" + schema(english.STEP_ANNOTATION, "assessment")

FINAL = final.original.COMMON + """
Check the visible problem for missing conditions and the reference for conflicts. Return
uncertain when the problem or reference cannot support a definite judgment. The sole support
target is verdict. The result object has the following schema:
""" + schema(final.REVIEW_PROMPT, "question_status")


def packet(task, row, binding, stage="initial", previous=None):
    """Include only the current question, its reference and validated same-paper predecessors."""
    require(task in ("step", "final_answer") and stage in STAGES, "Unknown annotation task")
    prev = {} if previous is None else previous
    require(isinstance(prev, dict) and prev.keys() == set(STAGES[stage]), "Wrong annotation stages")
    data = ref.verified_source(row, binding)
    system = COMMON + (STEP if task == "step" else FINAL)
    paper = digest([VERSION, task, binding, system])
    history = {}
    for name in STAGES[stage]:
        item = prev[name]
        require(item["paper"] == paper and item["stage"] == name
                and digest(item["value"]) == item["value_sha256"], "Changed or unrelated prior annotation")
        if not STAGES[name]:
            require(item["request_sha256"] == packet(task, row, binding, name)["request_sha256"],
                    "Independent annotation used a different prompt")
        history[name] = item["value"]
    instructions = step.INSTRUCTIONS[stage] if task == "step" else {
        "initial": "Check the final answer independently.",
        "blind": "Independently seek an equivalent solution or counterexample before judging.",
        "review": "Audit both independent judgments against the original evidence and resolve disagreements.",
        "final": "Check the reviewed verdict against all requested final outputs and source constraints."
    }[stage]
    body = dict(task=instructions, visible_problem={k: row[k] for k in ("question", "context")},
                student_solution=row["prediction"], exam_reference=data, reference_flags=binding["flags"],
                previous_annotations=history)
    messages = [dict(role="system", content=system),
                dict(role="user", content=json.dumps(body, sort_keys=True, ensure_ascii=False)
                     .replace("<|", "\\u003c|"))]
    return dict(paper=paper, stage=stage, messages=messages, request_sha256=digest(messages))


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def validate_support(source_data, value, targets):
    marks = {"M"+str(i) for i in range(1, len(source_data["marking"])+1)}
    answers = {"A"+str(i) for i, v in enumerate(source_data["label"], 1) if v.strip()}
    criteria, support = value["criteria"], value["support"]
    require(isinstance(criteria, dict) and criteria.keys() == marks, "Missing or invented marking criterion")
    for entry in criteria.values():
        require(isinstance(entry, dict) and set(entry) == {"status", "reason"} and nonempty(entry["reason"])
                and entry["status"] in ("applies", "not_applicable", "conflict", "insufficient"),
                "Invalid criterion review")
    require(isinstance(support, dict) and support.keys() == targets.keys(), "Unbound support")
    for target, claims in support.items():
        require(isinstance(claims, list) and claims, "Missing evidence for " + target)
        for item in claims:
            require(isinstance(item, dict) and set(item) == {"claim", "basis", "sources", "reason"}
                    and nonempty(item["claim"]) and nonempty(item["reason"]), "Invalid proposition")
            basis, ids = item["basis"], item["sources"]
            require(isinstance(ids, list) and all(isinstance(i, str) for i in ids)
                    and len(ids) == len(set(ids)) and set(ids) <= marks | answers, "Unknown or blank citation")
            require(basis in ("marking", "answer", "derived", "conflict", "missing"), "Unknown basis")
            if basis in ("marking", "answer"):
                require(ids and set(ids) <= (marks if basis == "marking" else answers), "Misattributed source")
            if basis in ("marking", "derived"):
                require(all(criteria[k]["status"] == "applies" for k in marks.intersection(ids)),
                        "Inapplicable criterion cited as evidence")
            if basis in ("conflict", "missing"):
                require(not targets[target], "Unresolved basis for a definite conclusion")


def receipt(task, row, binding, stage, previous, messages, value):
    """Validate an actual request and its output without granting publication status."""
    expected = packet(task, row, binding, stage, previous)
    require(messages == expected["messages"], "Delivered annotation request differs from the bound packet")
    require(isinstance(value, dict) and set(value) == {"criteria", "support", "result"}, "Unexpected annotation")
    result = value["result"]
    require(isinstance(result, dict), "Missing task result")
    if task == "step":
        require(set(result) == {"assessment", "coverage_notes", "errors", "uncertain_scopes", "decisions"},
                "Unexpected step result fields")
        prior = {k: v["value"]["result"] for k, v in (previous or {}).items()}
        checked = step.evidence(deepcopy(result), row["prediction"], stage, prior)
        targets = {e["root_id"]: e["status"] == "confirmed" for e in checked["errors"]}
        for error in checked["errors"]:
            require(set(error) == {"root_id", "claim", "reason", "correct_relation", "quote", "category",
                                   "premises", "depends_on", "status", "evidence_validation"},
                    "Unexpected error fields")
            if targets[error["root_id"]]:
                require(nonempty(error["quote"]) and error["evidence_validation"]["exact_match"],
                        "Confirmed error lacks a student passage")
        require(result["assessment"] != "insufficient_context" or not any(targets.values()),
                "Confirmed error on an unevaluable solution")
    else:
        final.validate_review(result)
        targets = {"verdict": result["verdict"] != "uncertain"}
    validate_support(binding["source"], value, targets)
    if any(v["status"] == "conflict" for v in value["criteria"].values()):
        require(result["uncertain_scopes"] if task == "step" else result["verdict"] == "uncertain",
                "Unreported source conflict")
    return dict(paper=expected["paper"], stage=stage, request_sha256=expected["request_sha256"],
                value=value, value_sha256=digest(value))


def inputs(cohort):
    """Iterate one ordered panel only. Never join a private source into a checker input."""
    source.verify_files(source.OUT, read(source.RECEIPT))
    papers = read(source.OUT/"public.json")
    references = read(source.OUT/"references_private.json")
    order = read(source.OUT/"registry.json")["cohorts"][cohort]
    for sid in order:
        yield papers[sid], references[sid]


def check_packets(cohort):
    """Check both independent passes and the final projection seen by a blind checker."""
    task, requests = TASKS[cohort], []
    for row, binding in inputs(cohort):
        checker = (english.direct_messages(row, english.STEP_DIRECT) if task == "step"
                   else final.direct_messages(row))
        visible = {k: row[k] for k in ("question", "context")}
        require(json.loads(checker[1]["content"]) == dict(visible, prediction=row["prediction"]),
                "Changed blind checker input")
        hashes = []
        for stage in ("initial", "blind"):
            job = packet(task, row, binding, stage)
            body = json.loads(job["messages"][1]["content"])
            require(body["exam_reference"] == binding["source"] and body["visible_problem"] == visible
                    and body["student_solution"] == row["prediction"] and not body["previous_annotations"],
                    "Missing reference field or unblinded annotation input")
            hashes.append(job["request_sha256"])
        requests.append([row["id"], *hashes])
    return dict(version=VERSION, cohort=cohort, papers=len(requests), inputs_sha256=digest(requests))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=tuple(TASKS))
    parser.add_argument("--paper", type=int, help="One-based within the selected cohort. Print its private packet.")
    args = parser.parse_args()
    if args.paper is None:
        print(json.dumps(check_packets(args.cohort)))
    else:
        for i, pair in enumerate(inputs(args.cohort), 1):
            if args.paper == i:
                print(json.dumps(packet(TASKS[args.cohort], *pair), ensure_ascii=False))
                break
        else:
            parser.error("Paper outside this cohort")
