"""Re-run the two source-matched historical applications with their frozen node14 modules."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import socket
import time
import traceback
from unittest.mock import patch

import native_final_experience as native
import rule_application as application


vr = application.m.vr
wire = application.m.c.r.trial.wire
node = application.m.c.r.t.node
runtime = application.m.c.r.t.p.final.base.runtime
infra = application.m.c.r.infrastructure
read = vr.read
save = wire.final.immutable
original = {"application": application.ROOT, "native": native.ROOT}
base = application.ROOT.parent
sources = base / "application_source_alignment_1212"
release = sources / "expert_release.json"
selection = sources / "application_selection.json"
label_release = base / "final_impact_labels_20261210/pilot_label_release.json"


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def output(kind):
    return original[kind].with_name(original[kind].name + "_fullref_1212")


def evidence_link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        check(destination.resolve() == source.resolve(), destination)
    else:
        check(not destination.exists(), destination)
        destination.symlink_to(source)


def source_scope(mats, rows):
    # Recorded before collecting new checker responses. These notes stay outside every model call.
    checks = {
        "a44ef95e": "For no slip the two facing material points share tangential velocity. Rigid-body torque and differentiated rolling constraints must use the same rotation sign and contact geometry. The side-push inference assumes the missing figure matches that contact arrangement.",
        "8335c62b": "D.n=-epsilon times the normal potential derivative for a linear isotropic dielectric and one fixed normal. At an uncharged interface the sign cancels between sides. A repaired component sign cannot certify a wrong adopted final.",
        "8d9b5467": "For a temperature-independent Hamiltonian and measure, differentiating the Boltzmann integral yields mean energy = -d(log Z)/d beta. Z proportional to beta^-3 gives 3/beta. Momentum and displacement each contribute one radial square Jacobian.",
        "2837079f": "At a fixed pivot the inward acceleration is -omega^2 r; signed angular acceleration provides the tangential term. A clockwise tilt right from the upward vertical gives a down-right increasing-angle tangent.",
        "2449b5ac": "No candidate. The retained RAG review calls the student's final minimum speed erroneous while its own correction derives the student's v_min^2=g(sqrt(L^2+H^2)-H). From v^2=L^2/t^2+(-H/t+gt/2)^2 the stationary t^2=2sqrt(L^2+H^2)/g satisfies the launch constraint. The official second answer conflicts with this optimum.",
        "c0502df2": "For longitudinal constant proper acceleration alpha from rest, v=c tanh(alpha*tau/c), dt/dtau=cosh(alpha*tau/c), and dv/dt=alpha/gamma^3. A fixed inertial boost and a derivative in accelerating coordinates require separate definitions.",
        "b9349af5": "In the two-body relative coordinate the gravitational parameter is G(m1+m2) and specific energy is v_rel^2/2-G(m1+m2)/r. At zero energy a nonradial orbit may escape, excluding collision. The test-mass limit must be stated.",
    }
    return dict(materials_sha256=vr.digest(mats), prior_independent_checks=vr.sha(original["native"] / "material_scope_audit.json"),
                rows={sid: dict(source=spec["source"], note=checks[spec["source"][:8]], material=vr.digest(mats[sid]))
                      for sid, spec in rows.items()}, human_gold=False, changed_or_excluded=0,
                scope="Source-only mathematical audit. Unchanged skill shares the original source review. No target label or target outcome enters checker input.")


def plan(kind):
    old, new = original[kind], output(kind)
    new.mkdir(parents=True, exist_ok=True)
    parent = read(old / "plan.json")
    for group in ["dependencies", "inputs"]:
        for name, digest in parent[group].items():
            check(vr.sha(old / name) == digest, name)
    listed = read(sources / "sources.json")
    bank = read(release)["sources"]
    choices = read(selection)
    bindings = {row["id"]: row for row in listed["bindings"]}
    check(set(bank) == {row["original_source"] for row in bindings.values()}, "source identity")
    check(set(choices["rows"]) == set(bindings), "missing routing")
    specs = read(original["application"] / "cases.json")
    old_sources = read(original["application"] / "source_audit.json")
    check(listed["old_sources"] == vr.sha(original["application"] / "source_audit.json"), "source freeze")
    check(listed["old_native"] == vr.sha(original["native"] / "candidate_materials.json"), "history freeze")
    check([(s["id"], s["source"]) for s in specs] == [(r["id"], r["source"]) for r in old_sources], "old bindings")
    rows = {}
    for s in specs:
        target, source = s["id"], s["source"]
        check(bindings[target]["original_source"] == source, target)
        ordinal = choices["rows"][target]
        rules = bank[source]["rules"]
        check((ordinal is None and not rules) or (type(ordinal) is int and 0 <= ordinal < len(rules)), target)
        text = "" if ordinal is None else rules[ordinal]
        if ordinal is not None:
            check(isinstance(text, str) and len(text.splitlines()) >= 3, source)
        rows[target] = dict(source=source, ordinal=ordinal, rule=text, applied=bool(text),
                            historical_review_sha256=vr.digest(bank[source]["review"]))
    common = ["public.json"]
    if kind == "application":
        for i, s in enumerate(specs):
            target = s["id"]
            if "shuffled_source" in s:
                # Preserve the original randomized-slot donor even when its new rule is empty.
                donor = next(v for v in reversed(specs) if v["rule_id"] != s["rule_id"])
                check(donor["source"] == s["shuffled_source"] and donor["rule"] == s["shuffled_rule"], target)
                rows[target]["shuffled_donor"] = donor["id"]
                s["shuffled_rule"] = rows[donor["id"]]["rule"]
            s["rule"] = rows[target]["rule"]
            s["rule_id"] = vr.digest(s["rule"]) if s["rule"] else None
        save(new / "cases.json", specs)
        common += ["benchmark.json", "judge_config.json"]
        canonical = read(old / "canonical_initial.json")
        for p in sorted((old / "canonical_judgments").glob("*.json")):
            val = read(p)
            check(p.stem not in canonical or canonical[p.stem] == val, p)
            canonical[p.stem] = val
        save(new / "canonical_initial.json", canonical)
        names = ["cases.json", "canonical_initial.json"]
    else:
        mats = read(old / "candidate_materials.json")
        rows = {k: rows[k] for k in mats}
        for sid, material in mats.items():
            row = rows[sid]
            view = material["rag_view"]
            source = bank[row["source"]]
            history = source["historical_submission"]
            check(view["historical_source_id"] == row["source"] == history["sample_id"], sid)
            check(view["historical_question"] == history["question"] and
                  view["historical_answer_lines"] == history["prediction_lines"], "changed historical answer " + sid)
            check(material["rule"]["historical_source_ids"] == [row["source"]], sid)
            material["rule"] = dict(material["rule"], text=row["rule"]) if row["applied"] else {}
            view["expert_review"] = source["review"]
        save(new / "candidate_materials.json", mats)
        common += ["source_nodes.json"]
        save(new / "material_scope_audit.json", source_scope(mats, rows))
        check(vr.sha(label_release) == parent["label_release_sha256"], "incorrect scoring labels")
        names = ["candidate_materials.json", "material_scope_audit.json"]
    for name in common:
        evidence_link(old / name, new / name)
    save(new / "routing.json", rows)
    names += common + ["routing.json"]
    save(new / "plan.json", dict(original_plan=vr.sha(old / "plan.json"), original_root=str(old),
         inputs={n: vr.sha(new / n) for n in names}, author_release=vr.sha(release),
         selection=vr.sha(selection), inventory=vr.sha(sources / "sources.json"),
         runner=vr.sha(Path(__file__)), generation="original checker, budgets, candidate limits, matched repeats",
         empty_policy=choices["empty_policy"], intent_questions=len(rows),
         delivered_questions=sum(r["applied"] for r in rows.values()), judge=parent.get("scoring", parent.get("evaluation")),
         conditions="Original public, original anonymized judge and reference labels. Three or two existing paired repetitions."))
    return read(new / "plan.json")


def verify(kind):
    old, new = original[kind], output(kind)
    p = read(new / "plan.json")
    check(p["original_plan"] == vr.sha(old / "plan.json") and p["runner"] == vr.sha(Path(__file__)), "changed plan/runner")
    check(p["author_release"] == vr.sha(release) and p["selection"] == vr.sha(selection)
          and p["inventory"] == vr.sha(sources / "sources.json"), "changed routing")
    for path, digest in {**read(old / "plan.json")["dependencies"], **p["inputs"]}.items():
        check(vr.sha(new / path) == digest, path)
    return p


def reuse_wire(kind, real):
    old, new = original[kind], output(kind)
    def one(folder, job, client, service, tokenizer, validator, stop):
        key, body = job
        rel = folder.relative_to(new)
        check(vr.digest(body) == key, "request digest")
        # Preserve stochastic replicas, source identity, arm, stage and plain/tools pairing.
        # An empty slot takes its paired no-material draw, including every downstream stage.
        scope = rel.parts
        donor = old / rel
        required_control = False
        if len(scope) >= 4 and scope[0] == "samples":
            sid = scope[2]
            if not read(new / "routing.json")[sid]["applied"]:
                substitutes = {"rule": "none"} if kind == "native" else {"rule_contract": "empty_contract"}
                if scope[3] in substitutes:
                    donor = old.joinpath(*scope[:3], substitutes[scope[3]], *scope[4:])
                    required_control = True
        dest = folder / "items" / key
        item = donor / "items" / key
        if (item / "result.json").is_file():
            check(read(item / "request.json") == body, item)
            saved = read(item / "result.json")
            check(saved["source_key"] == key and saved["raw_sha256"] == vr.sha(item / "raw.json")
                  and saved["request_sha256"] == vr.sha(item / "request.json"), item)
            for name in ["request.json", "raw.json", "result.json"]:
                evidence_link(item / name, dest / name)
            save(dest / "reuse.json", dict(original=str(item), raw=saved["raw_sha256"], request=saved["request_sha256"]))
        else:
            check(not required_control, f"Missing exact paired no-material request: {item}")
        return real(folder, job, client, service, tokenizer, validator, stop)
    return one


def check_port(port):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


def wait_card(new, allowed):
    while True:
        check(not (new / "STOP").exists(), "STOP requested")
        snap = node.host.resources()
        check(snap["disk_free_bytes"] > 10**10, "low disk space")
        for g in snap["gpus"]:
            if int(g[0]) in allowed and node.host.idle_card(dict(snap, gpus=[g])):
                return int(g[0])
        vr.atomic(new / "progress.json", dict(state="waiting_idle_gpu", eligible=allowed, unix=time.time()))
        time.sleep(20)


def execute(kind, allowed, port):
    old, new = original[kind], output(kind)
    with application.m.c.r.t.p.final.base.r.run_lock(new / "active.lock"), ExitStack() as stack:
        verify(kind)
        runtime.wait_detached(new, vr.sha(new / "plan.json"))
        if kind == "application":
            stack.enter_context(patch.object(application, "ROOT", new))
            application.configure()
        else:
            stack.enter_context(patch.object(native, "ROOT", new))
            native.v.ROOT = new
            native.v.configure()
        stack.enter_context(patch.object(wire, "one", reuse_wire(kind, wire.one)))
        stack.enter_context(patch.object(infra, "OUT", new))
        stack.enter_context(patch.object(infra, "verify", lambda: verify(kind)))
        gpu = wait_card(new, allowed)
        check_port(port)
        deployment = new / "services" / str(time.time_ns())
        with infra.service(deployment, gpu, port) as ctx:
            cases = read(new / ("cases.json" if kind == "application" else "public.json"))
            if kind == "native":
                cases = list(cases)
                preflight_native(new, ctx.tokenizer)
            for rep in range(3 if kind == "application" else 2):
                for offset in range(0, len(cases), 2):
                    vr.atomic(new / "progress.json", dict(state="running", repeat=rep, completed=offset,
                              gpu=gpu, port=port, unix=time.time()))
                    fn = application.case if kind == "application" else native.one
                    with ThreadPoolExecutor(2) as workers:
                        list(workers.map(lambda spec: fn(spec, rep, ctx), cases[offset:offset + 2]))
                if kind == "application":
                    application.grade(rep, ctx)
        summarize(kind, old, new)
        save(new / "complete.json", dict(generation_and_scoring_complete=True, result=vr.sha(new / "result.json"),
             plan=vr.sha(new / "plan.json"), service=str(deployment), release=vr.sha(deployment / "release.json")))
        vr.atomic(new / "progress.json", dict(state="generation_and_scoring_complete", unix=time.time()))


def preflight_native(new, tokenizer):
    mats = read(new / "candidate_materials.json")
    counts = {}
    for sid, row in read(new / "public.json").items():
        counts[sid] = {}
        for arm in native.MATERIALS:
            history = {} if arm == "none" else mats[sid][arm]
            data = dict(native.packet(row), untrusted_source_proposal={}, historical_experience=history)
            schema = native.schemas(row)["task"]
            body = wire.make_body(native.prompt("task", schema), data, schema, native.LIMITS["task"])
            tokens = len(tokenizer.apply_chat_template(body["messages"], tokenize=True, add_generation_prompt=True))
            check(tokens + native.LIMITS["task"] + 16384 <= 131072, (sid, arm))
            serialized = wire.compact(data)
            check(not native.m.c.r.trial.p.SENSITIVE.search(serialized) or native.typography_only(serialized), (sid, arm))
            counts[sid][arm] = tokens
    save(new / "context_preflight.json", counts)


def summarize(kind, old, new):
    rows = read(new / "routing.json")
    eligible = {sid for sid, row in rows.items() if row["applied"]}
    calls = list(new.glob("**/items/*/raw.json"))
    counts = dict(checker_total=len(calls), reused=sum(p.is_symlink() for p in calls))
    counts["new"] = counts["checker_total"] - counts["reused"]
    reports = {}
    if kind == "application":
        for rep in range(3):
            report = read(new / "reports" / f"repeat{rep}.json")
            baseline = read(old / "reports" / f"repeat{rep}.json")
            for arm in ["base", "empty_contract"]:
                check(report["details"][arm] == baseline["details"][arm], (arm, rep, "changed control"))
            reports[str(rep)] = {"intended": {}, "delivered": {}}
            for arm, values in report["details"].items():
                for name, detail in [("intended", values), ("delivered", [v for v in values if v["id"] in eligible])]:
                    reports[str(rep)][name][arm] = application.m.c.r.judge.judge.match.summarize(detail)
        counts["new_independent_judgments"] = len(list((new / "canonical_judgments").glob("*.json")))
    else:
        witnesses = read(label_release)["rows"]
        anonymous = {}
        key = {}
        for rep in range(2):
            outcome = {}
            for sid in rows:
                result = read(new / "samples" / str(rep) / sid / "result.json")
                old_result = read(old / "samples" / str(rep) / sid / "result.json")
                check(result["autonomous"] == old_result["autonomous"] and result["source_proposal"] == old_result["source_proposal"], sid)
                for arm, record in result["arms"].items():
                    if arm in ["none", "skill"]:
                        check(record == old_result["arms"][arm], ("changed control", rep, sid, arm))
                    for mode, final in record["results"].items():
                        tag = arm + "/" + mode
                        c = outcome.setdefault(tag, {"intended": Counter(), "delivered_rule_subset": Counter()})
                        assessed = [f["assessment"] for f in final["confirmation"].get("finals", [])]
                        predicted = ("incorrect" if "incorrect" in assessed else
                                     "correct" if assessed and all(v == "correct" for v in assessed) else "unknown")
                        observed = witnesses[sid]["final_status"]
                        for group in [c["intended"]] + ([c["delivered_rule_subset"]] if sid in eligible else []):
                            group["questions"] += 1
                            group["publications"] += len(final["published"])
                            group["questions_with_publication"] += bool(final["published"])
                            group["no_terminal_assessment"] += not bool(final["confirmation"].get("finals"))
                            group["gold_" + observed + "_predicted_" + predicted] += 1
                        for pub in final["published"]:
                            d = pub["candidate"]["diagnosis"]
                            token = hashlib.sha256(json.dumps([sid, d], sort_keys=True).encode()).hexdigest()
                            anonymous[token] = dict(id=sid, public=read(new / "public.json")[sid], diagnosis=d,
                                                     reference=witnesses[sid])
                            key.setdefault(token, []).append([rep, sid, arm, mode])
            reports[str(rep)] = outcome
        save(new / "blind_publications.json", anonymous)
        save(new / "publication_key.json", key)
    save(new / "result.json", dict(plan=vr.sha(new / "plan.json"), intent=len(rows), delivered=len(eligible),
         calls=counts, repetitions=reports, human_gold=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "verify", "run", "confirm"])
    parser.add_argument("kind", choices=original)
    parser.add_argument("--gpu", type=int, nargs="+", default=[4, 5, 6, 7])
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    directory = output(args.kind)
    if args.action == "plan":
        plan(args.kind)
    elif args.action == "verify":
        verify(args.kind)
    elif args.action == "confirm":
        node.confirm(directory, vr.sha(directory / "plan.json"))
    else:
        try:
            execute(args.kind, args.gpu, args.port or {"application": 19571, "native": 19572}[args.kind])
        except Exception as exc:
            vr.atomic(directory / f"failure_{time.time_ns()}.json", dict(error=repr(exc), traceback=traceback.format_exc()))
            raise
