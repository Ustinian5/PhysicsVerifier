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
