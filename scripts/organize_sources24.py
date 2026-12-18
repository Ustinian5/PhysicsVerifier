"""Source-only materialization for the 24-family experience organization study."""
import argparse
from collections import Counter
import json
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from rule_framework.verifier_english import case_text, review_text
from scripts.mix_sources33 import build
from scripts.select_sources33 import FULL, RELEASE, SOURCE, require, save

OUT = Path("experiments/source_org24")
WORK = Path("results/source_org24_20261218")
OLD = Path("experiments/source_mix33/frozen.json")
LOCK = "b564f99bf66fb9b5bb0554d9d147fd12b07235e8c74ff7ed38bb95a5fdeb9db5"


def sources():
    require(sha(OLD) == LOCK and build() == read(OLD), "Wrong selection")
    require(sha(RELEASE/"status.json") == "27dcf140302dd60a61b38cd41ba95b96bd254ff1dc1f0a60c9c0f23471c755e0",
            "Different review status")
    sel = read(RELEASE/"selection.json")
    aliases = {s: h for h, s in sel["blind"].items()}
    ids = read(OLD)["arms"]["mix"]
    require(len(ids) == len({sel["families"][s] for s in ids}) == 24, "Family overlap")
    states = read(RELEASE/"status.json")
    cases = FULL/"libraries/cases.json"
    delivery = FULL/"construction/reference_delivery.json"
    index = FULL/"analysis/review_comparison.json"
    receipt = read(FULL/"libraries/rag_source_acceptance.json")
    require(receipt["passed"] and not receipt["pending_overlaps"] and
            sha(cases) == receipt["cases_sha256"] == "85e857f7619491f4a031ae327d200bcb8a0683c23e835a5795b3ebff9641674d"
            and sha(delivery) == receipt["delivery_sha256"] == "bb67f80a32dc156f77fca293257ac260548115c3c4963ee4f49dd8936b664d61"
            and sha(index) == "95cf30ef0b468815d7720c89af57c58a11d178f8722b05bdd8afef820b375034",
            "Wrong full reference first reviews")
    rows = read(SOURCE)
    require(digest(rows) == read(delivery)["inputs_sha256"], "Inputs differ")
    original = {v["id"]: v for v in rows}
    records = {r["id"]: r["full_reference"] for r in read(index)["records"]}
    texts = {r["source_ids"][0]: r["text"] for r in read(cases)}
    source_map, flat = {}, {}
    for i, s in enumerate(sorted(ids, key=lambda x: digest(["org24", x])), 1):
        h, rec, key = aliases[s], records[s], f"S{i:02}"
        st = states[h]
        require(st["status"] == rec["status"] and st["review"] == rec["normalized_sha256"], h)
        source_map[key] = dict(alias=h, **st)
        if st["status"] != "error_found":
            require(s not in texts, "Unexpected replacement")
            continue
        review = json.loads(review_text(texts[s]))
        model = original[s]
        require(digest(review) == st["audit_digest"] and
                case_text(model["question"], model["prediction"], review) == texts[s], h)
        for e in review["key_errors"]:
            k = key + "." + e["id"]
            require(model["prediction"][e["start"]:e["end"]] == e["evidence"] and k not in flat, k)
            flat[k] = e["message"] + "\n" + e["correction"]
    require(len(flat) == 21, "Missing source errors")
    save(OUT/"sources.json", dict(mix=LOCK, sources=source_map, input_sha256=digest(flat),
                                  cases=sha(cases), reference=sha(delivery)))
    save(OUT/"flat.json", flat)
    save(WORK/"author/input.json", flat)
    print(Counter(v["status"] for v in source_map.values()), len(flat), digest(flat))


ARMS = ("flat", "merged", "structured")


def partition(flat, version):
    """Only multi-item merges can replace drafts. Keep untouched items exactly once."""
    drafts = version["drafts"]
    require(set(drafts) == set(flat) and all(v.strip() for v in drafts.values()), "Missing draft")
    member, merged = {}, {}
    for g in version["groups"]:
        keys = g["members"]
        require(len(set(keys)) == len(keys) >= 2 and set(keys) <= flat.keys() and
                not set(keys) & member.keys() and g["why"].strip() and g["text"].strip(),
                "Nonexclusive or ungrounded merge")
        member.update(dict.fromkeys(keys, min(keys)))
        merged[min(keys)] = g["text"]
    for k in drafts.keys() - member.keys():
        member[k], merged[k] = k, drafts[k]
    return member, dict(sorted(merged.items()))


def rendering(flat, version, index):
    member, merged = partition(flat, version)
    require(index.keys() == merged.keys(), "Graph coverage")
    numbers = {s: f"K{i:02}" for i, s in enumerate(merged, 1)}
    enriched = {}
    for s, body in merged.items():
        entry = index[s]
        require(set(entry) == {"obj", "when", "guard", "links"} and
                entry["obj"].strip() and entry["when"].strip(), "Missing route")
        lines = [entry["obj"] + " | " + entry["when"], body]
        if entry["guard"]:
            lines.append("Scope: " + entry["guard"])
        links = []
        for label, other in entry["links"]:
            require(other in merged and s != other and label in {"requires", "contrast", "related"},
                    "Bad link")
            links.append(label + " " + numbers[other])
        if links:
            lines.append("Links: " + ", ".join(links))
        enriched[s] = "\n".join(lines)
    return member, dict(flat=flat, merged=merged, structured=enriched)


def display(cards):
    return {k: f"[K{i:02}] {cards[k]}" for i, k in enumerate(sorted(cards), 1)}


def material(cards):
    return "\n\n".join(display(cards).values())


def describe(cards):
    text = material(cards)
    return dict(cards=len(cards), characters=len(text), utf8=len(text.encode()), digest=digest(text))


def author_file(stem):
    path = OUT/(stem + ".json")
    original = WORK/"author"/path.name
    if original.exists():
        save(path, read(original))
    return read(path)


def organize():
    flat = read(OUT/"flat.json")
    require(digest(flat) == read(OUT/"sources.json")["input_sha256"], "Wrong author input")
    merge, index = author_file("merge"), author_file("index")
    members, versions = rendering(flat, merge, index)
    if (WORK/"author/cards.json").exists():
        require(versions["merged"] == read(WORK/"author/cards.json"), "Different structural input")
    lengths = {k: describe(v) for k, v in dict(drafts=merge["drafts"], **versions).items()}
    save(OUT/"lengths.json", lengths)
    print({k: (v["cards"], v["characters"]) for k, v in lengths.items()})
    return members, versions


def freeze():
    organize()
    flat = read(OUT/"flat.json")
    bound, verified = author_file("bounds"), author_file("verified")
    require(set(bound) == set(verified) == set(flat), "Missing negative checks")
    for k, v in bound.items():
        require(v["statement"].strip() and v["proof"].strip() and
                type(verified[k]["valid"]) is bool and verified[k]["why"].strip(), k)
    overlap = author_file("overlap")
    require(sorted(overlap["read"]) == sorted(flat) and
            overlap["total"] == len(flat)*(len(flat)-1)//2, "Wrong overlap analysis")
    seen = set()
    for x, y, label, reason in overlap["pairs"]:
        require(x != y and {x,y} <= flat.keys() and frozenset([x,y]) not in seen and
                label in {"same","branch","related"} and reason.strip(), "Bad pair")
        seen.add(frozenset([x,y]))
    paths = ("protocol.md", "flat.json", "merge.json", "index.json", "lengths.json",
             "sources.json", "overlap.json", "bounds.json", "verified.json")
    save(OUT/"lock.json", {k: sha(OUT/k) for k in paths})
    print("lock", sha(OUT/"lock.json"))


def export(arm):
    """Recreate exactly the source-only library for inspection or downstream use."""
    lock = read(OUT/"lock.json")
    for path in ("flat.json", "merge.json", "index.json", "lengths.json"):
        require(sha(OUT/path) == lock[path], f"Changed source artifact {path}")
    _, arms = rendering(read(OUT/"flat.json"), read(OUT/"merge.json"), read(OUT/"index.json"))
    require(describe(arms[arm]) == read(OUT/"lengths.json")[arm], "Length or content drift")
    print(material(arms[arm]), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"sources": sources, "organize": organize, "freeze": freeze}
    parser.add_argument("stage", choices=[*actions, *ARMS])
    key = parser.parse_args().stage
    if key in actions:
        actions[key]()
    else:
        export(key)
