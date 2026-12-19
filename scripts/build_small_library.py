"""Model-neutral, offline construction. Advance until the next isolated job needs a reply."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from rule_framework import compact_library as lib
from rule_framework.verified_resume import digest, read, sha
from scripts import select_sources33 as pick, mix_sources33 as mix
from scripts.select_sources33 import require, save

PROMPTS = Path(__file__).resolve().parents[1] / "rule_framework"


def text(value):
    return isinstance(value, str) and bool(value.strip())


def fields(row, keys):
    require(isinstance(row, dict) and set(row) == set(keys), f"Expected only {keys}")


def isolation(scope):
    refs = {**{"dev/"+k:s for k,s in scope["development"].items()},
            **{"reserved/"+k:s for k,s in scope["reserved"].items()}}
    return refs, pick.FamilyScreen([dict(id=k, question=s) for k,s in refs.items()])


def public_pool(scope):
    """Accept only public stems and isolation metadata. Never send the exclusion pool to a model."""
    fields(scope, ("sources", "families", "development", "reserved", "exclude", "merge"))
    sources, targets, family = scope["sources"], scope["development"], scope["families"]
    for mapping in (sources, targets, family, scope["reserved"], scope["merge"]):
        require(isinstance(mapping, dict) and all(text(k) and text(v) for k,v in mapping.items()),
                "Expected ID to text mapping")
    require(sources and targets and set(sources) == set(family), "Incomplete family registry")
    require(not set(sources) & (targets.keys() | scope["reserved"].keys()), "Shared problem IDs")
    require(all("." not in t for t in targets), "Use development aliases without periods")
    merge = scope["merge"]
    require(merge.keys() <= set(family.values()) and set(merge.values()) <= set(family.values())
            and not set(merge.values()) & merge.keys(), "Supply flattened family merges")
    require(isinstance(scope["exclude"], list) and all(text(f) for f in scope["exclude"])
            and set(scope["exclude"]) <= set(family.values()), "Missing or unknown excluded family")
    refs, guard = isolation(scope)
    close = pick.similar_stems(list(refs.values()), list(sources.values()))
    blocked = set(scope["exclude"])
    flags = {}
    ref_ids = list(refs)
    for (sid, stem), hits in zip(sources.items(), close, strict=True):
        reasons = [x["reason"]+"/"+x["heldout_id"] for x in guard.matches(dict(id=sid, question=stem))]
        reasons.extend("lexical/"+ref_ids[i] for i,_ in hits)
        if reasons:
            flags[sid] = sorted(set(reasons))
            blocked.add(family[sid])
    # Known family links already apply to the top-six shortlist.
    banned = {merge.get(f, f) for f in blocked}
    pool = {s:merge.get(f, f) for s,f in family.items() if merge.get(f, f) not in banned}
    require(pool and any(pick.words(sources[s]) for s in pool)
            and all(pick.words(stem) for stem in targets.values()), "English BM25 needs usable stems")
    lexical = pick.rank(sources, targets, pool)
    candidates = pick.shortlist(lexical, pool)
    return dict(scope=digest(scope), candidates=candidates, excluded=sorted(set(sources)-pool.keys()),
                flags=flags, families={c:pool[s] for c,s in candidates.items()},
                bm25={t:{s:row[s] for s in candidates.values()} for t,row in lexical.items()})


def demand_ids(targets, needs):
    fields(needs, targets)
    for row in needs.values():
        require(isinstance(row, list) and len(row) in (2, 3) and all(text(r) for r in row)
                and len(set(row)) == len(row), "Need 2-3 distinct operations per problem")
    return {t:[f"{t}.{i+1}" for i in range(len(needs[t]))] for t in targets}


def choose(pool, needs, matches, *, size, seed):
    ids, families = pool["candidates"], pool["families"]
    keys = demand_ids(pool["bm25"], needs)
    valid = set().union(*keys.values())
    fields(matches, ids)
    blocked = set()
    for c, row in matches.items():
        fields(row, ("hits", "why", "risk"))
        require(isinstance(row["hits"], dict) and set(row["hits"]) <= valid and text(row["why"])
                and all(type(x) is int and x in (1, 2) for x in row["hits"].values())
                and isinstance(row["risk"], list) and set(row["risk"]) <= keys.keys(), "Bad match "+c)
        if row["risk"]:
            blocked.add(families[c])
    available = {ids[c]:f for c,f in families.items() if f not in blocked}
    require(type(size) is int and 0 < size <= len(set(available.values())), "Insufficient distinct families")
    hits = {ids[c]:row["hits"] for c,row in matches.items() if ids[c] in available}
    order = sorted(keys, key=lambda t: digest(["round",seed,t]))
    rounds = (size+len(order)-1)//len(order)
    near, joint = pick.choose(available, keys, hits, pool["bm25"], order*rounds, size)
    lanes = {"near":near, "joint":joint}
    sequences = {k:[x["source"] for x in rows] for k,rows in lanes.items()}
    selected, slots = mix.interleave(sequences, available, mix.ORDER, size)
    require(len({available[k] for k in selected}) == size, "Repeated family")
    return dict(pool=digest(pool), needs=digest(needs), matches=digest(matches),
                excluded_families=sorted(blocked), order=order, ranking=lanes, slots=slots,
                ids=selected, families={s:available[s] for s in selected})


def review_messages(sample, taxonomy):
    """Original full reference and student line protocol, without assuming a particular catalog size."""
    from scripts import run_corrected_extraction as original
    from scripts.generate_experience_rules import experience_120b_prompt
    fields(sample, ("id", "question", "prediction", "official_reference"))
    require(all(text(sample[k]) for k in ("id","question","prediction")), "Incomplete source")
    _, user = experience_120b_prompt(sample, taxonomy, 2)
    payload = json.loads(user)
    payload.update(original.reference_fields(sample["official_reference"]))
    return [dict(role="system", content=(PROMPTS/"build_review_prompt.txt").read_text().rstrip("\n")),
            dict(role="user", content=json.dumps(payload, ensure_ascii=False, sort_keys=True)
                 .replace("<|", "\\u003c|"))]


def verify_payload(guard, body):
    """Block an embedded reserved question anywhere in the actual model-visible data."""
    from rule_framework.oss120b_construction import question_key, question_template
    payload = json.loads(body[1]["content"])

    def strings(obj):
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, (list, dict)):
            for item in obj.values() if isinstance(obj, dict) else obj:
                yield from strings(item)

    prediction = "".join(x["text"] for x in payload.pop("prediction_lines"))
    visible = "\n".join(strings(payload))
    actual = dict(id=payload["sample_id"], question=payload["question"], prediction=prediction,
                  context=visible)
    require(not guard.matches(actual), "Quarantine review with possible held-out text")
    # The long-span guard deliberately ignores short exact fragments. Check whole
    # reserved stems in short fields too, including every taxonomy and rubric string.
    full = question_key(visible+"\n"+prediction)
    normalized = question_template(visible+"\n"+prediction)
    require(not any((key and key in full) or (len(template) >= 12 and template in normalized)
                    for key,template,_ in guard.refs.values()), "Embedded reserved stem")


def unpack(sample, taxonomy, response):
    """Retain failures, never repair a failed first response or replace its source."""
    from scripts.generate_experience_rules import normalize_120b_experience
    try:
        answer = json.loads(response) if isinstance(response, str) else response
        value = normalize_120b_experience(answer, sample=sample, taxonomy=taxonomy,
                                         max_rules_per_sample=2, legacy_symbolic=False)
    except (ValueError, TypeError, KeyError) as exc:
        return dict(status="invalid_output", reason=str(exc)[:180]), []
    rules = [dict(id=f"{sample['id']}.{i}", source=sample["id"], errors=r["source_error_ids"],
                  text="\n".join(r[k] for k in ("title","trigger","check_logic")))
             for i,r in enumerate(value["experience_rules"])]
    audit = value["semantic_audit"]
    location = {e["id"]:[e["line_start"],e["line_end"]] for e in audit["key_errors"]}
    return dict(status=audit["status"], lines=location), rules


def messages(prompt, payload):
    return [dict(role="system", content=(PROMPTS/prompt).read_text().strip()),
            dict(role="user", content=json.dumps(payload, ensure_ascii=False, sort_keys=True)
                 .replace("<|", "\\u003c|"))]


def versions():
    files = [PROMPTS/name for name in ("library_needs.txt", "library_match.txt", "build_review_prompt.txt",
                                       "oss120b_construction.py", "organization_bench99.py",
                                       "organization_followup.py", "verifier_english.py", "review_fields.py")]
    files += [Path(module.__file__) for module in (lib, pick, mix)]
    files += [Path(__file__).with_name(name) for name in ("build_small_library.py", "run_corrected_extraction.py",
              "generate_experience_rules.py", "prepare_checker_alignment.py")]
    return {p.name:sha(p) for p in files}


def advance(run):
    """Emit isolated requests. Re-running verifies all old decisions before accepting more."""
    src = run/"input"
    config, scope = read(src/"config.json"), read(src/"scope.json")
    fields(config, ("size", "seed", "batches", "selector", "author"))
    require(type(config["seed"]) is int and all(type(config[k]) is int and config[k]>0
            for k in ("size","batches")), "Invalid run limits")
    for key in ("selector","author"):
        require(isinstance(config[key], dict) and text(config[key].get("model")), "Missing model")
    pool = public_pool(scope)
    save(run/"setup.json", dict(config=config, scope=digest(scope), version=1, files=versions()))
    save(run/"pool.json", pool)
    targets = scope["development"]
    charges, pending = {}, []

    def request(task, role, body):
        spec = dict(task=task, profile=config[role], messages=body)
        token = digest(spec)
        save(run/"requests"/(task+".json"), dict(spec, request=token))
        path = run/"replies"/(task+".json")
        receipt = run/"receipts"/(task+".json")
        if not path.exists():
            require(not receipt.exists(), "Restore recorded first reply instead of retrying: "+task)
            pending.append(task)
            return None
        reply = read(path)
        fields(reply, ("request","profile","answer","usage"))
        require(reply["request"] == token and reply["profile"] == spec["profile"],
                "Reply profile or input drift: "+task)
        used = reply["usage"]
        fields(used, ("input","cached","output"))
        require(all(type(v) is int and v>=0 for v in used.values()) and used["input"]>0
                and used["cached"]<=used["input"], "Invalid token counts")
        charges[task] = dict(role=role, request=token, receipt=sha(path), **used)
        save(receipt, charges[task])
        value = reply["answer"]
        if role == "selector" and isinstance(value, str):
            value = json.loads(value)
        return value

    needs = request("needs", "selector", messages("library_needs.txt", targets))
    if pending:
        return dict(pending=pending)
    demand_ids(targets, needs)
    ids = pool["candidates"]
    count = min(len(ids), config["batches"])
    ratings = {}
    for i in range(count):
        batch = {k:scope["sources"][ids[k]] for k in sorted(ids)[i::count]}
        reply = request(f"match{i}", "selector", messages("library_match.txt",
                        dict(development=targets, needs=needs, candidates=batch)))
        if f"match{i}" not in pending:
            fields(reply, batch)
            ratings.update(reply)
    if pending:
        return dict(pending=pending)
    plan = choose(pool, needs, ratings, size=config["size"], seed=config["seed"])
    save(run/"selection.json", plan)
    if not (src/"samples.json").exists() or not (src/"taxonomy.json").exists():
        return dict(selected=plan["ids"], waiting_for=["input/samples.json","input/taxonomy.json"])
    # The only access to source solutions is after the selection is bound.
    samples, taxonomy = read(src/"samples.json"), read(src/"taxonomy.json")
    fields(samples, plan["ids"])
    save(run/"inputs.json", dict(samples=digest(samples), taxonomy=digest(taxonomy)))
    jobs = {}
    _, guard = isolation(scope)
    for i, sid in enumerate(plan["ids"], 1):
        sample = samples[sid]
        require(sample["id"] == sid and sample["question"] == scope["sources"][sid],
                "Source does not match selected public stem")
        body = review_messages(sample, taxonomy)
        verify_payload(guard, body)
        jobs[f"review{i:04}"] = (sample, body)
    results, rules = {}, []
    for task, (sample, body) in jobs.items():
        answer = request(task, "author", body)
        if task in pending:
            continue
        state, items = unpack(sample, taxonomy, answer)
        results[sample["id"]] = dict(task=task, **state)
        rules.extend(items)
    if pending:
        return dict(pending=pending)
    product = lib.publish(rules)
    costs = {role:sum(v["input"]+v["output"] for v in charges.values() if v["role"] == role)
             for role in ("selector","author")}
    summary = dict(sources=len(results), states=dict(Counter(v["status"] for v in results.values())),
                   rules=product["manifest"]["count"], characters=product["manifest"]["characters"],
                   tokens=costs, total_tokens=sum(costs.values()))
    save(run/"provenance.json", dict(setup=sha(run/"setup.json"), selection=digest(plan), inputs=sha(run/"inputs.json"),
                                    sources=results, receipts=charges, summary=summary, **product["manifest"]))
    save(run/"library.json", product["library"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Run directory with input/config.json and input/scope.json")
    print(json.dumps(advance(parser.parse_args().directory), ensure_ascii=False, indent=2))
