"""Source-only inputs and provenance for the frozen three-way library comparison.

No model/client calls. The question lists precede any author or grading material.
"""
from __future__ import annotations

from pathlib import Path
import json

from rule_framework.current_120b_tree import current_catalog
from rule_framework.verified_resume import digest, read, sha
from scripts import audit_sources33 as old, select_sources33 as pick
from scripts.select_sources33 import require, save

ROOT = Path("experiments/expert_sources33")
WORK = Path("results/expert_sources33_20261219")
MIX = Path("experiments/source_mix33/frozen.json")
PROMPT = "b8cba1fa22a317960c928925b9add276582b428ac132d05a2e265f47dae0431f"
SOURCE_HASH = "6e01f87d9d9f9bce753a04ed719378876627e3f53e4d3b4a28387663ccf6a6f7"
MIX_HASH = "b564f99bf66fb9b5bb0554d9d147fd12b07235e8c74ff7ed38bb95a5fdeb9db5"
BUDGETS = (6, 12, 24)
FIELDS = ("title", "trigger", "check_logic")


def lists():
    raw = old.locked()
    require(sha(MIX) == MIX_HASH and read(MIX)["input_sha256"] == sha(pick.RELEASE / "selection.json"),
            "Mixed list or parent changed")
    arms = {name: raw["arms"][name] for name in ("near", "joint")}
    arms["mix"] = read(MIX)["arms"]["mix"]
    ids = set().union(*arms.values())
    require(all(len(seq) == len(set(seq)) == 24 for seq in arms.values())
            and len({raw["families"][s] for s in ids}) == len(ids) == 33
            and set(arms["mix"]) <= set(arms["near"] + arms["joint"]), "Wrong source union")
    order = sorted(ids, key=lambda s: digest(["expert-sources", s]))
    sources = {f"S{i:02}": sid for i, sid in enumerate(order, 1)}
    names = {s: k for k, s in sources.items()}
    return sources, {k: [names[s] for s in seq] for k, seq in arms.items()}


def material():
    catalog = current_catalog()
    bundle = pick.FULL / "tree_release_20261211/tree_bundle.json"
    require(sha(bundle) == read(catalog.parents[1] / "latest_120b_tree.json")["bundle_sha256"],
            "Unbound reference taxonomy")
    require(sha(pick.SOURCE) == SOURCE_HASH, "Historical submissions changed")
    rows = {row["id"]: row for row in read(pick.SOURCE)}
    require(len(rows) == 1952, "Source ID mismatch")
    return rows, read(bundle)["taxonomy"]


def packet(row, taxonomy):
    from scripts import run_corrected_extraction as e
    instructions = e.AUDIT_PROMPT_FILE.read_text(encoding="utf-8").rstrip("\n")
    require(digest(instructions) == PROMPT, "Prompt changed")
    config = dict(prompt_profile=e.en.PROFILE, reference_profile=e.REFERENCE_PROFILE,
                  audit_system_prompt=instructions)
    system, user = e.request_messages("extract_experience",
        dict(sample=row, taxonomy=taxonomy, max_rules_per_sample=2), config)
    data = json.loads(user["content"])
    fields = e.reference_fields(row["official_reference"])
    require(system == dict(role="system", content=instructions) and user["role"] == "user"
            and data["question"] == row["question"] and data["sample_id"] == row["id"]
            and data["max_rules_per_sample"] == 2 and len(data["topics"]) == 123
            and data["prediction_lines"] == [dict(line=i, text=t) for i,t in
                 enumerate(row["prediction"].splitlines(keepends=True), 1)]
            and data == {**{k: data[k] for k in ("question", "sample_id", "prediction_lines",
                                                   "max_rules_per_sample", "topics")}, **fields},
            "Author visibility mismatch")
    return dict(instructions=instructions, input=[user])


def validate(answer, row, taxonomy):
    from scripts.generate_experience_rules import normalize_120b_experience
    return normalize_120b_experience(answer, sample=row, taxonomy=taxonomy,
                                     max_rules_per_sample=2, legacy_symbolic=False)


def text_rules(value):
    return ["\n".join(r[k] for k in FIELDS) for r in value["experience_rules"]]


def distribution(alias):
    """Decode the original message for a single isolated author."""
    user, = alias["input"]
    payload = json.loads(user["content"])
    return dict(instructions=alias["instructions"], payload=payload)


def prepare(model):
    require(model == "gpt-6.3-astra", "Only fresh 6.3 first reviews are admissible")
    sources, arms = lists()
    rows, taxonomy = material()
    jobs = {}
    for code, sid in sources.items():
        visible = packet(rows[sid], taxonomy)
        path = WORK / "author" / code
        save(path / "input.json", distribution(visible))
        record = dict(source=sid, visible=digest(visible), file=sha(path / "input.json"),
                      origin="new_agent", characters=len(visible["instructions"])+len(visible["input"][0]["content"]))
        jobs[code] = record
    lock = dict(arms=arms, budgets=list(BUDGETS), primary=24, author=model, effort="medium",
                prompt=PROMPT, source_inputs=SOURCE_HASH, mix=MIX_HASH, protocol=sha(ROOT / "protocol.md"),
                taxonomy=digest(taxonomy), jobs=jobs, gold=sha(Path("experiments/local_judge33/annotations.json")),
                task="First response only. No substitution. Per-rule support, two of three votes.")
    save(ROOT / "lock.json", lock)
    return lock


def seal():
    lock = read(ROOT / "lock.json")
    require(prepare(lock["author"]) == lock, "Author inputs drifted")
    states, entries = collect(lock["jobs"], WORK, "R")
    snapshot = dict(lock=sha(ROOT / "lock.json"), states=states, entries=entries)
    save(ROOT / "rules.json", snapshot)
    return snapshot


def collect(jobs, work, prefix):
    """Read each first response once; assign blind labels within this wave."""
    rows, taxonomy = material()
    status, entries = {}, {}
    for code, spec in jobs.items():
        file = work / "author" / code / "answer.json"
        require(file.is_file(), f"Missing first response {code}")
        row = rows[spec["source"]]
        status[code] = dict(sha256=sha(file), rules=[])
        try:
            answer = read(file)
            normalized = validate(answer, row, taxonomy)
        except (ValueError, KeyError, TypeError) as exc:
            status[code].update(status="invalid_output", invalid=str(exc)[:180])
        else:
            status[code].update(status=normalized["semantic_audit"]["status"])
            for j, text in enumerate(text_rules(normalized)):
                rule = answer["experience_rules"][j]
                entries[f"{code}.{j}"] = dict(source=code, text=text, errors=rule["source_error_ids"])
    ordered = sorted(entries, key=lambda k: digest(["rule-blank", k]))
    indexed = {}
    for i, name in enumerate(ordered, 1):
        rid = f"{prefix}{i:03}"
        indexed[rid] = dict(entries[name], original=name)
        status[indexed[rid]["source"]]["rules"].append(rid)
    return status, indexed


def claims():
    papers = read(old.GOLD / "labels.json")
    require(digest(papers) == "107d6427a79cb5e03d0f4989bf0a94eaea9df016b5c986ce89975eaf51444585"
            and sha(Path("experiments/local_judge33/annotations.json")) ==
            "ae62d8caf8f5e7b70cda18df17af59c41854420a8c1cf4d8c27421933c01bc9b", "Gold drift")
    values = {}
    for i, paper in enumerate(papers, 1):
        save(WORK / "blind" / f"T{i:02}.json", {k: paper[k] for k in ("question","context","prediction")})
        for root in paper["roots"]:
            require(paper["prediction"].count(root["quote"]) == 1, "Bad reference")
            values[old.target_code(i, root)] = [root[k] for k in ("claim","correct_relation","quote")]
    require(len(values) == 127 and digest(values) ==
            "a0d22e820cfa80e8959f3efc30a54bf7195b80c8ceda9455a42f6fcd93d41d2b", "Claims changed")
    save(WORK / "blind/targets.json", values)
    return values


def groups(ids, panel):
    order = sorted(ids, key=lambda r: digest(["reading-33", panel, r]))
    return {panel + str(i): order[i::3] for i in range(3)}


def pack():
    return distribute(seal()["entries"], ROOT, WORK)


def distribute(entries, root, work):
    targets = claims()
    manifest = dict(rules=sha(root / "rules.json"), guide=sha(ROOT / "reading.md"),
                    targets=digest(targets), assignments={})
    for panel in ("a", "b"):
        for job, ids in groups(entries, panel).items():
            data = {k: entries[k]["text"] for k in ids}
            save(work / "blind" / f"{job}.json", data)
            manifest["assignments"][job] = dict(ids=ids, content=digest(data))
    save(root / "readers.json", manifest)
    return manifest
