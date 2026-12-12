"""Release source-matched 16/8-question results after the corresponding original audits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import rerun_expert_applications as exp

read, check, save = exp.read, exp.check, exp.save
vr = exp.vr


def counts(rows):
    hits = sum(row["hits"] for row in rows)
    gt = sum(row["gt"] for row in rows)
    published = sum(row["published"] for row in rows)
    return dict(hits=hits, published=published, roots=gt, P=hits/published if published else 0,
                R=hits/gt if gt else 0, F1=2*hits/(published+gt) if published+gt else 0)


def application(new):
    reports = [read(new / "reports" / f"repeat{rep}.json") for rep in range(3)]
    routes = read(new / "routing.json")
    arms = list(reports[0]["details"])
    out = {}
    for name, ids in [("all_registered", set(routes)), ("rules_delivered", {s for s, r in routes.items() if r["applied"]})]:
        out[name] = {}
        for arm in arms:
            data = [[r for r in report["details"][arm] if r["id"] in ids] for report in reports]
            for rep, rows in enumerate(data):
                check(len(rows) == len(ids), (arm, rep, name))
                if name == "all_registered":
                    f = reports[rep]["scores"][arm]["all_published"]["f1"]
                    check(abs(f - counts(rows)["F1"]) < 1e-12, "publication denominator")
            out[name][arm] = dict(repeats=[counts(rows) for rows in data],
                                  pooled_descriptive=counts([item for rows in data for item in rows]))
    shuffled = []
    for rep, report in enumerate(reports):
        check(len(report["shuffled_controls"]) == 4, "shuffled donor missing")
        shuffled.append(dict(repeat=rep, registered=4, delivered=sum(bool(routes[sid].get("shuffled_donor")) and
            routes[routes[sid]["shuffled_donor"]]["applied"] for sid in report["shuffled_controls"]),
            findings=sum(len(v["findings"]) for v in report["shuffled_controls"].values())))
    return dict(metrics=out, shuffled=shuffled, paired_per_repeat=[r["paired"] for r in reports],
                independent_questions=16, replications=3, human_gold=False,
                evaluation="Historical step scoring counts all published findings. The pooled counts describe three repeats of the same questions.")


def native(new, old):
    # Exact reuse is based on the final diagnosis object and the same public response, not a label prediction.
    prior = read(old / "unique_publication_source_audit.json")
    prior_case = read(old / "samples" / str(prior["replica"]) / prior["case"] / "result.json")
    arm, mode = prior["arm"].split("/")
    prior_publications = prior_case["arms"][arm]["results"][mode]["published"]
    check(len(prior_publications) == 1, "unexpected old audited pool")
    old_diag = prior_publications[0]["candidate"]["diagnosis"]
    blind = read(new / "blind_publications.json")
    audits = {}
    pending = {}
    for token, record in blind.items():
        check(token == hashlib.sha256(json.dumps([record["id"],record["diagnosis"]],sort_keys=True).encode()).hexdigest(), token)
        if record["id"] == prior["case"] and record["diagnosis"] == old_diag:
            audits[token] = dict(method="identical archived independent physics/source review", correct_final_objection=True,
                                 correct_root_attribution=False, witness_covered=False,
                                 reason=prior["root_attribution"], frozen_audit=vr.sha(old / "unique_publication_source_audit.json"))
        else:
            pending[token] = record
    if pending:
        packet = new / "novel_blind_publications.json"
        save(packet, pending)
        reviews = new / "independent_physics_review.json"
        check(reviews.is_file(), f"{len(pending)} new anonymous publication(s) require physics review: {packet}")
        decisions = read(reviews)
        check(decisions["packet_sha256"] == vr.sha(packet) and set(decisions["rows"]) == set(pending), "wrong independent review")
        for token, judgement in decisions["rows"].items():
            check(all(type(judgement[field]) is bool for field in ("correct_final_objection", "correct_root_attribution","witness_covered"))
                  and judgement["reason"].strip(), "incomplete physics judgment")
            audits[token] = judgement
    # Unblind only after all physics/source judgments have been frozen.
    key = read(new / "publication_key.json")
    check(set(audits) == set(key), "missing publication audit")
    detail = read(new / "result.json")
    groups = {}
    for token, occurrences in key.items():
        for rep, sid, treatment, mode in occurrences:
            arm = treatment + "/" + mode
            group = groups.setdefault(str(rep), {}).setdefault(arm, Counter())
            group["published"] += 1
            for name in ["correct_final_objection","correct_root_attribution","witness_covered"]:
                group[name] += audits[token][name]
    for rep, arms in detail["repetitions"].items():
        for arm, groupsizes in arms.items():
            group = groups.setdefault(rep, {}).setdefault(arm, Counter())
            check(group["published"] == groupsizes["intended"]["publications"], (rep, arm))
    return dict(independent_questions=8, replications=2, labels_sha256=vr.sha(exp.label_release),
                results=detail["repetitions"], publication_audits=audits, audited_by_arm=groups,
                evaluation="Eight previously exposed questions, five nonexhaustive witnesses and three correct controls. No exhaustive root F1.",
                human_gold=False)


def release(kind):
    new, old = exp.output(kind), exp.original[kind]
    plan = exp.verify(kind)
    complete = read(new / "complete.json")
    check(complete["plan"] == vr.sha(new / "plan.json") and complete["result"] == vr.sha(new / "result.json"), kind)
    service = Path(complete["service"]) / "release.json"
    check(complete["release"] == vr.sha(service), "service release changed")
    check(all(v == 0 for v in read(service)["gauges"].values()), "pending requests at service release")
    stamps = Counter()
    for raw in new.glob("**/items/*/raw.json"):
        item = raw.parent
        result = read(item / "result.json")
        check(result["raw_sha256"] == vr.sha(raw) and result["request_sha256"] == vr.sha(item / "request.json")
              and result["source_key"] == item.name, item)
        if raw.is_symlink():
            check((item / "reuse.json").exists(), "missing reuse evidence")
        stamps["reused" if raw.is_symlink() else "new"] += 1
    measured = read(new / "result.json")["calls"]
    check(stamps["reused"] == measured["reused"] and stamps["new"] == measured["new"], "wrong call count")
    values = application(new) if kind=="application" else native(new, old)
    save(new / "final_release.json", dict(**values, intended=plan["intent_questions"], delivered=plan["delivered_questions"],
         calls=measured, plan=complete["plan"], generated_result=complete["result"],
         service_release=complete["release"], reviewer_script=vr.sha(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=exp.original)
    release(parser.parse_args().kind)
