"""Offline reference contract for frozen 30B solutions. No model or reward data from rollouts."""
import hashlib
import math

from rule_framework.oss120b_construction import question_key
from rule_framework.verified_resume import digest
from rule_framework.verifier_english import exam_answer


VERSION = "combined_language_bench_reference_v2"
PUBLIC = ("id", "question", "context", "prediction")
META = ("id", "question", "context", "marking", "answer_type")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def public(row):
    """The checker sees exactly the historical problem and 30B submission."""
    data = {k: row[k] for k in PUBLIC}
    require(all(isinstance(v, str) and (k == "context" or v.strip()) for k, v in data.items()),
            "Invalid frozen checker input")
    return data


def source_key(question):
    return hashlib.sha256(question_key(question).encode()).hexdigest()


def project(sample):
    """Whitelist fields even inside marking entries. Retain blank slots and raw ordering."""
    meta = sample["metadata"]
    require(isinstance(meta, dict) and set(META) <= meta.keys(), "Missing source metadata")
    data = {k: meta[k] for k in META}
    if "unit" in meta:
        data["unit"] = meta["unit"]
    data["label"] = exam_answer(sample["label"])
    require(all(isinstance(data[k], str) and data[k].strip() for k in ("id", "question", "context")),
            "Missing source identity, question or background")
    for key in ("unit", "answer_type"):
        if key in data:
            require(isinstance(data[key], list) and all(isinstance(x, str) for x in data[key]),
                    "Invalid " + key)
    marks = data["marking"]
    require(isinstance(marks, list) and marks, "Missing marking criteria")
    for point in marks:
        require(isinstance(point, dict) and set(point) == {"desc", "pt"}
                and isinstance(point["desc"], str) and point["desc"].strip()
                and type(point["pt"]) in (int, float) and math.isfinite(point["pt"]) and point["pt"] >= 0,
                "Unexpected marking entry")
    return data


def flags(source):
    # Descriptive only. Do not align by array lengths, discard repeated marks or fill empty answers.
    labels, marks = source["label"], source["marking"]
    units = source.get("unit", [])
    return dict(blank_labels=[i for i, a in enumerate(labels, 1) if not a.strip()],
                repeated_descriptions=len({m["desc"] for m in marks}) != len(marks),
                answer_type_count_differs=len(source["answer_type"]) != len(labels),
                unit_count_differs=any(u.strip() for u in units) and len(units) != len(labels))


def bind(row, location, source_id, expected_label, sample):
    """The caller selects the rollout and position. Independently verify the row at that position."""
    require(set(location) == {"rollout_id", "sample_index", "sample_position"}
            and all(type(n) is int and n >= 0 for n in location.values())
            and sample["index"] == location["sample_index"], "Wrong sample index or location")
    data = project(sample)
    require(data["label"] == expected_label and source_key(data["question"]) == source_id,
            "Source answer or question changed")
    require("".join(row["question"].split()) == "".join(data["question"].split()),
            "Frozen and source questions differ beyond whitespace")
    return dict(source_id=source_id, location=location, public_sha256=digest(public(row)),
                source=data, field_sha256={k: digest(v) for k, v in data.items()}, flags=flags(data))


def verified_source(row, binding):
    """Use only the original fields in a binding already pinned by the bench manifest."""
    source = binding["source"]
    projected = project(dict(label=source["label"], metadata=source))
    require(source == projected and binding["public_sha256"] == digest(public(row))
            and binding["source_id"] == source_key(source["question"])
            and source_key(row["question"]) == binding["source_id"]
            and binding["field_sha256"] == {k: digest(v) for k, v in source.items()}
            and binding["flags"] == flags(source), "Reference no longer matches the paper")
    return source
