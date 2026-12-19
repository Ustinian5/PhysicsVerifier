"""Anonymous rule-to-root votes and comparison of the preselected libraries.

'resolve' creates the independent third ballots. 'report' and 'recount'
read only the submitted votes, sealed rules and public experiment records.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import expert_sources33 as exp
from scripts import score_mix_sources33 as mix
from scripts.expert_sources33 import ROOT, WORK, require, save

VOTES = ROOT / "reviews"
LOCK = "ae46823d6594c199d8d1683eec25a4af342aa5cd153aa846a948ee31d1bd23cd"


def bound():
    lock = read(ROOT / "lock.json")
    sources, arms = exp.lists()
    require(sha(ROOT / "lock.json") == LOCK and lock["arms"] == arms
            and {k: r["source"] for k, r in lock["jobs"].items()} == sources
            and lock["protocol"] == sha(ROOT / "protocol.md"), "Source lock changed")
    bank, guide = read(ROOT / "rules.json"), read(ROOT / "readers.json")
    require(bank["lock"] == LOCK and sha(ROOT / "rules.json") == guide["rules"]
            and sha(ROOT / "reading.md") == guide["guide"], "Rule publication drift")
    rules, states = bank["entries"], bank["states"]
    require(set(states) == set(sources), "Missing first answer")
    reverse = {}
    for s, trial in states.items():
        rs = trial["rules"]
        require(trial["status"] in ("no_error_found", "uncertain", "invalid_output", "error_found")
                and (not rs or trial["status"] == "error_found") and len(rs) <= 2, "Bad state")
        for rid in rs:
            require(rid not in reverse and rules[rid]["source"] == s and rules[rid]["text"].strip(),
                    "Mismatched rule")
            reverse[rid] = s
    require(set(rules) == set(reverse), "Unbound rules")
    annotations = Path("experiments/local_judge33/annotations.json")
    require(sha(annotations) == lock["gold"] and guide["targets"] ==
            "a0d22e820cfa80e8959f3efc30a54bf7195b80c8ceda9455a42f6fcd93d41d2b", "Wrong gold")
    valid = {f"T{i:02}.{e['root_id']}" for i,p in enumerate(read(annotations)["annotations"], 1)
             for e in p["annotation"]["result"]["errors"]}
    require(len(valid) == 127, "Missing root IDs")
    return arms, bank, valid, guide


def check_evidence(rule, values):
    require(isinstance(values, list) and len(values) == 2 and
            all(isinstance(v, str) and v.strip() for v in values) and values[0] in rule,
            f"Unbound rule excerpt: {values}")


def nominations(rules, valid, guide, directory=None):
    directory = VOTES if directory is None else directory
    panels, pairs, files = [], set(), {}
    for panel in ("a", "b"):
        supported = set()
        for job, ids in exp.groups(rules, panel).items():
            spec = guide["assignments"][job]
            require(spec["ids"] == ids and spec["content"] ==
                    digest({r: rules[r]["text"] for r in ids}), "Reader assignment drift")
            path = directory / f"{job}.json"
            ballot = read(path)
            files[job] = sha(path)
            require(set(ballot) == set(ids), f"Missing rules {job}")
            for r, opinion in ballot.items():
                require(set(opinion) == {"note", "yes", "close"} and opinion["note"].strip()
                        and isinstance(opinion["yes"], dict) and isinstance(opinion["close"], dict)
                        and set(opinion["yes"]).isdisjoint(opinion["close"]), "Incomplete assessment")
                for target, reason in opinion["close"].items():
                    require(target in valid and reason.strip(), f"Invalid near pair {job} {r} {target}")
                    pairs.add((r,target))
                for target, data in opinion["yes"].items():
                    require(target in valid, f"Invalid target {target}")
                    check_evidence(rules[r]["text"], data)
                    pairs.add((r,target))
                    supported.add((r,target))
        panels.append(supported)
    ids = {f"P{i:03}": list(pair) for i,pair in enumerate(
        sorted(pairs, key=lambda p: digest(["third",p])),1)}
    return panels, dict(pairs=ids, sources=files, groups=exp.groups(ids,"c"))


def resolve():
    _, bank, valid, guide = bound()
    distribute_third(bank, valid, guide, ROOT, WORK)


def distribute_third(bank, valid, guide, root, work):
    _, check = nominations(bank["entries"], valid, guide, root / "reviews")
    targets = exp.claims()
    for job, ids in check["groups"].items():
        data = {}
        for pair in ids:
            r, t = check["pairs"][pair]
            data[pair] = dict(rule=bank["entries"][r]["text"], target=t, evidence=targets[t])
        save(work / "blind" / f"{job}.json", data)
    save(root / "third.json", check)
    print("Independent review pairs", len(check["pairs"]))


def votes(rules, valid, guide, root=None):
    directory = VOTES if root is None else root / "reviews"
    panels, check = nominations(rules, valid, guide, directory)
    require(check == read((root or ROOT) / "third.json"), "Unsealed third round")
    files = check["sources"].copy()
    pairs = {}
    for job, ids in check["groups"].items():
        path = directory / f"{job}.json"
        answers = read(path)
        files[job] = sha(path)
        require(set(answers) == set(ids), f"Missing third votes {job}")
        for pair, values in answers.items():
            r, t = check["pairs"][pair]
            require(isinstance(values, list) and len(values) == 3 and type(values[0]) is bool,
                    f"Missing judgment {pair}")
            check_evidence(rules[r]["text"], values[1:])
            pairs[r,t] = [(r,t) in panel for panel in panels] + [values[0]]
    return pairs, files


def summarize(arms, bank, positives, misses, budgets=exp.BUDGETS):
    rules, states = bank["entries"], bank["states"]
    links = defaultdict(set)
    for rid, target in positives:
        links[rules[rid]["source"]].add(target)
    runs = {}
    for arm, members in arms.items():
        runs[arm] = {}
        previous = set()
        for n in budgets:
            selected = members[:n]
            counts = Counter(t for s in selected for t in links[s])
            reached = set(counts)
            texts = [rules[r]["text"] for s in selected for r in states[s]["rules"]]
            result = exp.old.counts(selected, links, misses)
            result.update(sources=len(selected), rules=len(texts), characters=sum(map(len, texts)),
                          states=dict(Counter(states[s]["status"] for s in selected)),
                          helpful_sources=sum(bool(links[s]) for s in selected),
                          roots_reached=sorted(reached), roots_added=sorted(reached - previous),
                          lost_if_removed={s: sum(counts[t] == 1 for t in links[s]) for s in selected})
            runs[arm][str(n)] = result
            previous = reached
    return runs


def score():
    arms, bank, valid, guide = bound()
    decisions, files = votes(bank["entries"], valid, guide)
    previous = exp.pick.RELEASE / "coverage.json"
    require(sha(previous) == mix.PARENT, "Wrong pure miss split")
    misses = set(read(previous)["pure_misses"])
    require(len(misses) == 107 and misses <= valid, "Wrong reference")
    main = {p for p, flags in decisions.items() if sum(flags) >= 2}
    controls = dict(first_two={p for p,flags in decisions.items() if all(flags[:2])},
                    unanimous={p for p,flags in decisions.items() if all(flags)})
    runs = summarize(arms, bank, main, misses)
    margin = mix.margins(runs, "mix")
    drops = {n: mix.removal(runs, "mix", n) for n in mix.SIZES}
    comparisons = {n: {name: mix.difference(runs["mix"][n], runs[name][n], misses)
                       for name in mix.ORDER} for n in mix.SIZES}
    strict = {}
    for name, pairs in controls.items():
        alt = summarize(arms, bank, pairs, misses)
        strict[name] = dict(roots={arm: {n: x["roots"] for n,x in levels.items()}
                                   for arm,levels in alt.items()}, margin=mix.margins(alt,"mix"))
    stable = min(margin["24"], strict["first_two"]["margin"]["24"], *drops["24"].values()) > 0
    return dict(lock=LOCK, publication=sha(ROOT / "rules.json"), readers=sha(ROOT / "readers.json"),
                third=sha(ROOT / "third.json"), ballots=files, potential_pairs=len(bank["entries"])*len(valid),
                third_reviewed=len(decisions), supported=len(main), runs=runs,
                confirmed=[dict(rule=r,target=t,votes=decisions[r,t]) for r,t in sorted(main)],
                comparisons=comparisons, margin=margin, strict=strict,
                drop_one_margin=drops, mix_robust_on_development=stable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","seal","resolve","report","recount"))
    stage = parser.parse_args().stage
    if stage == "prepare":
        exp.prepare("gpt-6.3-astra")
    elif stage == "seal":
        exp.pack()
    elif stage == "resolve":
        resolve()
    else:
        record = score()
        file = ROOT / "results.json"
        if stage == "report":
            save(file, record)
        require(record == read(file), "Published result changed")
        for arm, rows in record["runs"].items():
            for n, row in rows.items():
                print(arm, n, *(row[k] for k in ("rules", "papers", "roots", "missed")))
        print("Primary margins", record["margin"], "Stable", record["mix_robust_on_development"])


if __name__ == "__main__":
    main()
