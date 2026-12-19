"""Frozen example using the original mixed source ranking. No target inputs at publication."""
from pathlib import Path

from rule_framework import compact_library as lib
from rule_framework.verified_resume import digest, read, sha
from scripts.select_sources33 import require, save

ROOT = Path("experiments/small_library")
WORK = Path("results/small_library_20261219")
OLD = Path("experiments/expert_mix48")
PRIOR = Path("experiments/expert_sources33")
GUIDE = Path("rule_framework/compact_review.txt")
SIZES = (12, 24)
PINS = {
    OLD/"lock.json": "1bc704c46a136f9b9bde10ae264fa2cdb2471b046fed0769fea0905d6e48a77c",
    OLD/"rules.json": "8ac71012dc59559066da16f0a5cc2ff2fc204d3f1575ee5cac35a08aa89d8fb7",
    PRIOR/"lock.json": "ae46823d6594c199d8d1683eec25a4af342aa5cd153aa846a948ee31d1bd23cd",
    PRIOR/"rules.json": "887c7a8e2a3e2b6490b4272407bbbd0d837d3243ed3df1c91ed58d247a477a3b",
    OLD/"usage.json": "484174656a5615a8a74ed5efb7aef2dc1fe989d1ebc8f4c1362e0f3ef7d73d15",
}


def sources(size):
    for path, pin in PINS.items():
        require(sha(path) == pin, f"Different source batch {path}")
    lock = read(OLD/"lock.json")
    selection = read(OLD/"selection.json")
    require(lock["selection"] == sha(OLD/"selection.json") and 0 < size <= len(lock["order"]),
            "Unknown source prefix")
    banks = {p: read(p/"rules.json") for p in (PRIOR, OLD)}
    rows, records = [], {}
    for i, alias in enumerate(lock["order"][:size]):
        job = lock["jobs"][alias]
        bank = banks[PRIOR if job["origin"] == "expert_sources33" else OLD]
        state = bank["states"][alias]
        sid = job["source"]
        require(selection["ids"][i] == sid, "Source order drift")
        records[alias] = dict(position=i+1, source=sid, family=selection["families"][sid],
                              request=job["visible"], response=state["sha256"], status=state["status"])
        for j, rid in enumerate(sorted(state["rules"], key=lambda k: bank["entries"][k]["original"])):
            rule = bank["entries"][rid]
            require(rule["source"] == alias and rule["original"] == f"{alias}.{j}", "Author order drift")
            rows.append(dict(id=rid, source=alias, errors=rule["errors"], text=rule["text"]))
    require(len(set(v["family"] for v in records.values())) == size, "Repeated family")
    return rows, records


def packet_lock(write=False):
    jobs = {}
    for n in SIZES:
        rows, _ = sources(n)
        for panel in "abc":
            seed = f"{panel}{n}"
            data, _ = lib.packet(rows, seed)
            jobs[seed] = dict(size=n, rules=len(rows), groups=len(data), packet=digest(data))
            if write:
                save(WORK/"packets"/(seed+".json"), data)
    lock = dict(protocol=sha(ROOT/"protocol.md"), guide=sha(GUIDE),
                program=sha(Path(lib.__file__)), historical={str(k): v for k,v in PINS.items()},
                readers=jobs, model="gpt-6.3-astra", effort="medium")
    if write:
        save(ROOT/"lock.json", lock)
    return lock


LOCK = "a64f0ffdd31fc2e060c0572f60942174a7de514467f7bd11082b354eedeba90e"


def decisions(n):
    jobs = [f"{k}{n}" for k in "abc"]
    return {k: read(ROOT/"decisions"/(k+".json")) for k in jobs}


def release():
    require(sha(ROOT/"lock.json") == LOCK and packet_lock() == read(ROOT/"lock.json"), "Changed trial")
    frozen = {}
    files = {}
    for n in SIZES:
        rows, records = sources(n)
        ballots = decisions(n)
        files.update({k: sha(ROOT/"decisions"/(k+".json")) for k in ballots})
        methods = {}
        for method in lib.MODES:
            product = lib.publish(rows, method, ballots)
            report = product["manifest"]
            ids = [x["rule"] for x in report["trace"] if x["action"] == "publish"]
            methods[method] = dict(kept=ids, characters=report["characters"],
                                   library_hash=report["library_hash"], manifest=digest(report))
        frozen[str(n)] = dict(sources=list(records), methods=methods)
    return dict(lock=LOCK, files=files, usage=sha(ROOT/"usage.json"), sizes=frozen)


def export(n, directory, mode="original"):
    """The checking model receives library.json alone. Everything else is for provenance."""
    require(n in SIZES, "Use a verified release size")
    frozen = read(ROOT/"retention.json")
    require(frozen == release(), "Changed retention decision")
    rows, background = sources(n)
    bundle = lib.publish(rows, mode, decisions(n) if mode in ("choice","equivalent") else None)
    require(digest(bundle["manifest"]) == frozen["sizes"][str(n)]["methods"][mode]["manifest"],
            "Mismatched export")
    save(directory/"provenance.json", dict(sources=background, **bundle["manifest"]))
    save(directory/"library.json", bundle["library"])


RETENTION = "534c0a164946d7c5b2bc7f0b4f5a33ad9d6aae9fc3ff237ac049ec6bcb17f94b"


def uniform_expectation(groups, links):
    """Sum root inclusion probabilities. Choices are independent across sources, not roots."""
    from math import prod
    return sum(1-prod(sum(t not in links[r] for r in ids)/len(ids) for ids in groups.values())
               for t in sorted(set().union(*links.values())))


def score():
    require(sha(ROOT/"retention.json") == RETENTION and release() == read(ROOT/"retention.json"),
            "Freeze identical retention choices before scoring")
    from scripts import score_expert_mix48 as grade
    from scripts.score_source_pairs20 import POLICIES
    reference = grade.score()
    require(reference == read(OLD/"results.json"), "Prior evidence changed")
    fees = read(OLD/"usage.json")
    readers = read(ROOT/"usage.json")
    output = {}
    for n in SIZES:
        rows, records = sources(n)
        group = lib.groups(rows)
        variants = read(ROOT/"retention.json")["sizes"][str(n)]["methods"]
        panel = list(decisions(n))
        cost = grade.summary(fees, grade.MATCH + tuple(records))
        extra = grade.summary(readers, panel)
        policies = {}
        for name, accept in POLICIES.items():
            links = {r["id"]: set() for r in rows}
            for pair in reference["confirmed"]:
                if pair["rule"] in links and accept(pair["votes"]):
                    links[pair["rule"]].add(pair["target"])
            original = set().union(*links.values())
            if name == "majority":
                require(sorted(original) == reference["runs"][str(n)]["roots_reached"], "Baseline changed")
            else:
                require(len(original) == reference["strict"][name][str(n)]["roots"], "Strict drift")
            measures = {}
            for k, spec in variants.items():
                supported = set().union(*(links[r] for r in spec["kept"]))
                measures[k] = dict(rules=len(spec["kept"]), characters=spec["characters"],
                                   roots=len(supported), papers=len({t.split(".")[0] for t in supported}),
                                   lost=sorted(original-supported),
                                   charge=cost["total"]+(extra["total"] if k in ("choice","equivalent") else 0))
            policies[name] = dict(methods=measures, uniform_mean=uniform_expectation(group, links))
        output[str(n)] = dict(base=cost, readers=extra, policies=policies)
    return dict(retention=RETENTION, reference=sha(OLD/"results.json"), sizes=output)


def verify():
    """Use restricted originals locally. Never simulate a model answering a new prompt."""
    from scripts import build_small_library as build, expert_sources33 as base
    pick = build.pick
    stems, development = pick.stems()
    mask = pick.screen(stems, development)
    require(mask == read(pick.WORK/"family_mask.json"), "Original isolation drift")
    reference = read(pick.RELEASE/"selection.json")
    reserved = {r["id"]:pick.text(r) for r in read(pick.SCOPE)["heldout"]
                + read(pick.HIPHO)["question_references"]}
    scope = dict(sources=stems, development=development, reserved=reserved,
                 families={**mask["kept"], **mask["excluded"]},
                 exclude=sorted(set(mask["excluded"].values())), merge=reference["merged_components"])
    pool = build.public_pool(scope)
    expected = read(OLD/"selection.json")
    require(pool["candidates"] == reference["candidates"]
            and pool["excluded"] == sorted(mask["excluded"])
            and sha(pick.RELEASE/"selection.json") == expected["selection"], "Candidate drift")
    for n in SIZES:
        plan = build.choose(pool, reference["needs"], reference["ratings"], size=n, seed=20261217)
        require(plan["ids"] == expected["ids"][:n] and plan["slots"] == expected["slots"][:n]
                and all(plan["ranking"][k] == v[:n] for k,v in expected["ranking"].items())
                and plan["families"] == {s:expected["families"][s] for s in plan["ids"]},
                "Different author selection")
    material, taxonomy = base.material()
    _, guard = build.isolation(scope)
    require(digest(taxonomy) == read(OLD/"lock.json")["taxonomy"], "Different topic catalog")
    prior, ledger = sources(max(SIZES))
    replay = []
    for alias,spec in ledger.items():
        row = material[spec["source"]]
        sample = {k:row[k] for k in ("id","question","prediction","official_reference")}
        system, user = build.review_messages(sample, taxonomy)
        build.verify_payload(guard, [system, user])
        request = dict(instructions=system["content"], input=[user])
        folder = base.WORK/"author"/alias
        require(system["role"] == "system" and digest(request) == spec["request"]
                and read(folder/"input.json") == base.distribution(request)
                and sha(folder/"answer.json") == spec["response"], "Request/response drift "+alias)
        state, rules = build.unpack(sample, taxonomy, read(folder/"answer.json"))
        require(state["status"] == spec["status"], "Review status changed")
        old = [r for r in prior if r["source"] == alias]
        require([(r["text"],r["errors"]) for r in rules] == [(r["text"],r["errors"]) for r in old],
                "Original text or provenance changed")
        replay.extend(rules)
        n = spec["position"]
        if n in SIZES:
            original = read(ROOT/"retention.json")["sizes"][str(n)]["methods"]["original"]
            require(lib.publish(replay)["manifest"]["library_hash"] == original["library_hash"],
                    "Published text drift")
    print("Verified ranked prefixes, full author requests, responses, and published checks", SIZES)


def main():
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("recount", "export", "verify"))
    cli.add_argument("--size", type=int, choices=SIZES, default=12)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--mode", choices=lib.MODES, default="original")
    args = cli.parse_args()
    if args.action == "export":
        if not args.out:
            cli.error("Specify an output directory with --out")
        require(sha(ROOT/"retention.json") == RETENTION, "Changed release")
        export(args.size, args.out, args.mode)
    else:
        if args.action == "verify":
            verify()
        report = score()
        require(report == read(ROOT/"results.json"), "Different published scores")
        export(12, ROOT/"example")
        for k, data in report["sizes"].items():
            print(k, {m: v["roots"] for m, v in data["policies"]["majority"]["methods"].items()})


if __name__ == "__main__":
    main()
