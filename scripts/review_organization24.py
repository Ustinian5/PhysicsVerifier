"""Blind nomination, matched ballots and offline recount for the 24-source study."""
import argparse
from collections import Counter, defaultdict
from string import ascii_lowercase

from rule_framework.verified_resume import digest, read, sha
from scripts.organize_sources24 import ARMS, OUT, WORK, describe, rendering
from scripts.select_sources33 import RELEASE, require, save

LOCK = "7fc994b7e0c58ff18fcdcfa96ef389cb00c59f57de334faeba3022d741ecdf2c"
AUDIT = OUT/"reviews"
# Each person has exactly one library; independent readers get different aliases.
SCREENS = dict(jade="merged", birch="flat", ash="structured",
               coral="structured", fern="merged", dune="flat")


def sealed():
    require(sha(OUT/"lock.json") == LOCK and
            all(sha(OUT/k) == pin for k, pin in read(OUT/"lock.json").items()), "Unsealed libraries")
    members, versions = rendering(read(OUT/"flat.json"), read(OUT/"merge.json"), read(OUT/"index.json"))
    lengths = read(OUT/"lengths.json")
    require(all(describe(v) == lengths[k] for k, v in versions.items()), "Display drift")
    return members, versions


def library(arm, versions):
    return {f"K{i:02}": s for i, s in enumerate(sorted(versions[arm]), 1)}


def target_data():
    # Only called after the author release. Bind the 127 claims to frozen original quotes.
    from scripts import audit_sources33 as prior
    _, _, _, papers = prior.originals()
    claims = {prior.target_code(i, e): [e["claim"], e["correct_relation"], e["quote"]]
              for i, p in enumerate(papers, 1) for e in p["roots"]}
    require(claims == read(prior.PACK/"claims.json") and len(claims) == 127, "Claim mismatch")
    return claims, prior.pure_misses(papers)


def pack():
    _, versions = sealed()
    claims, missed = target_data()
    root = WORK/"blind"
    parts = [dict() for _ in range(5)]
    for t in sorted(claims):
        parts[(int(t[1:3])-1)//7][t] = claims[t]
    for i, part in enumerate(parts):
        save(root/f"claims{i}.json", part)
    visits = {}
    for name, arm in SCREENS.items():
        cards = {k: versions[arm][s] for k, s in library(arm, versions).items()}
        visits[name] = digest(cards)
        save(root/f"{name}.json", cards)
    save(OUT/"assignment.json", dict(lock=LOCK, packets=[digest(v) for v in parts],
                                     claims=digest(claims), keys=sorted(claims), missed=sorted(missed),
                                     screens=visits))
    print([len(v) for v in parts], len(claims), len(missed))


def screening(assignment, members, versions):
    all_pairs = set()
    for job, arm in SCREENS.items():
        cards = library(arm, versions)
        require(digest({k: versions[arm][s] for k, s in cards.items()}) == assignment["screens"][job],
                "Different material")
        values = read(AUDIT/f"{job}.json")
        require(sorted(values) == assignment["keys"], f"Incomplete read by {job}")
        for t, row in values.items():
            require(isinstance(row, list), f"Not a list at {job}/{t}")
            seen = set()
            for k, answer, reason in row:
                require(k in cards and k not in seen and answer in ("yes", "close") and reason.strip(),
                        f"Unknown or repeated nomination {job} {t} {k}")
                seen.add(k)
                all_pairs.add((t, members[cards[k]]))
        print(job, len(values), sum(map(len, values.values())))
    return all_pairs


def anchor(members):
    require(sha(RELEASE/"evidence.json") == "64e986a6fac41285e21c9b78c5c02e515c2acbc35e7934f0d6ca15f9771804da",
            "Original evidence changed")
    keys = {v["alias"]: k for k, v in read(OUT/"sources.json")["sources"].items()}
    evidence = {(r["target"], members[keys[r["source"]] + "." + r["error"]])
                for r in read(RELEASE/"evidence.json") if r["source"] in keys}
    require(len({t for t, _ in evidence}) == 33, "Wrong anchor")
    return evidence


def candidates(members, versions):
    assignments = read(OUT/"assignment.json")
    require(assignments["lock"] == LOCK and len(assignments["keys"]) == 127 and
            len(assignments["missed"]) == 107, "Different assignment")
    nominations = screening(assignments, members, versions)
    old = anchor(members)
    cases = {}
    for i, (t, k) in enumerate(sorted(nominations | old), 1):
        cards = [("flat", x) for x in sorted(members) if members[x] == k]
        cards.extend([("merged", k), ("structured", k)])
        cases[f"C{i:03}"] = dict(target=t, key=k, cards=cards)
    for i, (k, check) in enumerate(sorted(read(OUT/"verified.json").items()), 1):
        if check["valid"]:
            cards = [("flat", k), ("merged", members[k]), ("structured", members[k])]
            cases[f"N{i:02}"] = dict(target=k, key=members[k], cards=cards)
    print("screened blocks", len(nominations), "anchor", len(old), "total", len(cases))
    return cases


def choices(case, reader, entry):
    order = sorted(entry["cards"], key=lambda x: digest(["order", reader, case, x]))
    return dict(zip(ascii_lowercase, order))


def layout(cases):
    # Every independent match reader sees all variants, without method names or previous votes.
    ordered = sorted(cases, key=lambda x: digest(["batch", x]))
    count = (len(cases) + 31)//32
    return {f"vote{reader}{j:02}": ordered[j::count]
            for reader in "abc" for j in range(count)}


def packets():
    members, versions = sealed()
    cases = candidates(members, versions)
    claims, misses = target_data()
    assignment = read(OUT/"assignment.json")
    require(assignment["claims"] == digest(claims) and assignment["missed"] == sorted(misses),
            "Target drift")
    negative = read(OUT/"bounds.json")
    manifest = dict(sources={k: sha(AUDIT/f"{k}.json") for k in SCREENS},
                    assignment=sha(OUT/"assignment.json"), cases=digest(cases), jobs={})
    for job, keys in layout(cases).items():
        packet = {}
        for key in keys:
            entry = cases[key]
            t = entry["target"]
            item = dict(target=t, claim=claims[t]) if key.startswith("C") else dict(valid=negative[t])
            item["alternatives"] = {c: versions[arm][s] for c, (arm, s) in
                                    choices(key, job[4], entry).items()}
            packet[key] = item
        manifest["jobs"][job] = dict(keys=keys, sha256=digest(packet))
        save(WORK/"blind"/f"{job}.json", packet)
    save(OUT/"ballots.json", manifest)
    print("jobs", [(k, len(v["keys"])) for k, v in manifest["jobs"].items()])


def marks(row, options, versions):
    require(set(row) == {"yes", "why"} and row["why"].strip() and
            isinstance(row["yes"], dict) and row["yes"].keys() <= options.keys(), "Unknown vote")
    supported = set()
    for letter, quote in row["yes"].items():
        arm, s = options[letter]
        require(isinstance(quote, str) and len(quote.strip()) >= 2 and quote in versions[arm][s],
                f"Unbound quote {letter}: {quote!r}")
        supported.add((arm, s))
    return supported


def votes(cases, versions):
    manifest = read(OUT/"ballots.json")
    jobs = layout(cases)
    require(sha(OUT/"assignment.json") == manifest["assignment"] and
            {k: sha(AUDIT/f"{k}.json") for k in SCREENS} == manifest["sources"] and
            digest(cases) == manifest["cases"] and
            {k: v["keys"] for k, v in manifest["jobs"].items()} == jobs, "Ballot drift")
    counts, readers = defaultdict(Counter), defaultdict(set)
    for job, keys in jobs.items():
        reader = job[4]
        path = AUDIT/f"{job}.json"
        data = read(path)
        require(set(data) == set(keys), f"Incomplete job {job}")
        for k in keys:
            require(reader not in readers[k], "Double vote")
            readers[k].add(reader)
            try:
                counts[k].update(marks(data[k], choices(k, reader, cases[k]), versions))
            except ValueError as exc:
                raise ValueError(f"{job}/{k}: {exc}") from exc
    require(readers.keys() == cases.keys() and all(v == set("abc") for v in readers.values()),
            "Incomplete panel")
    return counts


def tally(cases, counts, old_roots, missed, threshold):
    # Majority belongs to one specific text. Do not pool different flat cards in a block.
    reached = {arm: defaultdict(set) for arm in ARMS}
    harm = {arm: set() for arm in ARMS}
    for code, row in cases.items():
        for (arm, s), n in counts[code].items():
            if n < threshold:
                continue
            if code.startswith("N"):
                harm[arm].add(row["target"])
            else:
                reached[arm][row["target"]].add(s)
    result = {}
    for arm in ARMS:
        roots = set(reached[arm])
        flat = set(reached["flat"])
        papers = {t.split(".")[0] for t in roots}
        cards = {s for group in reached[arm].values() for s in group}
        result[arm] = dict(roots=len(roots), papers=len(papers), missed=len(roots & missed),
                           retained=len(roots & old_roots), outside_previous=sorted(roots-old_roots),
                           lost_previous=sorted(old_roots-roots), added=sorted(roots-flat),
                           lost=sorted(flat-roots), risky=sorted(harm[arm]), useful_cards=len(cards),
                           evidence={k: sorted(v) for k, v in sorted(reached[arm].items())})
    return result


def block_changes(cases, counts, members):
    """Separate gains/losses on untouched drafts from changes on grouped sources."""
    size = Counter(members.values())
    groups = {"single": [], "combined": []}
    for key, row in cases.items():
        if key.startswith("C"):
            groups["combined" if size[row["key"]] > 1 else "single"].append(key)
    result = {}
    for name, keys in groups.items():
        yes = {arm: {k for k in keys if any(a == arm and votes >= 2
                                           for (a, _), votes in counts[k].items())}
               for arm in ARMS}
        result[name] = {arm: dict(block_pairs=len(y), added=sorted(y - yes["flat"]),
                                  lost=sorted(yes["flat"] - y)) for arm, y in yes.items()}
    return result


def report():
    members, versions = sealed()
    cases = candidates(members, versions)
    counts = votes(cases, versions)
    old = {k for k, _ in anchor(members)}
    missed = set(read(OUT/"assignment.json")["missed"])
    result = {name: tally(cases, counts, old, missed, n) for n, name in
              ((2, "majority"), (3, "unanimous"))}
    result["by_block"] = block_changes(cases, counts, members)
    result["ballots"] = sha(OUT/"ballots.json")
    result["votes"] = {job: sha(AUDIT/f"{job}.json") for job in layout(cases)}
    result["decisions"] = {k: dict(target=item["target"], block=item["key"],
                                   texts=[[arm, s, counts[k][arm, s]] for arm, s in item["cards"]])
                           for k, item in cases.items()}
    save(OUT/"results.json", result)
    print("arm, roots, papers, missed, retained, added, lost, risk count")
    for label in ("majority", "unanimous"):
        for arm, row in result[label].items():
            print(label, arm, *(row[m] for m in ("roots","papers","missed","retained","added","lost")),
                  len(row["risky"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"pack": pack, "packets": packets, "report": report}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
