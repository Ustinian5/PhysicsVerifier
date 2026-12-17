"""Phase 1: select source families from public stems only, before unblinding audits."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from rule_framework.verified_resume import read, sha, digest
from scripts.prepare_checker_alignment import similar_stems, FamilyScreen

ROOT = Path("results")
STEP = ROOT / "qwen30b_step_verifier"
BLIND = STEP / "english_blind_verifier"
FULL = BLIND / "full_reference_units"
BENCH = ROOT / "combined_language_bench_reference_v2"
SCOPE = FULL / "construction/build_scope.json"
SOURCE = FULL / "construction/inputs.json"
SCREEN = BLIND / "rule_coverage_20261213/in/historical_alignment_1212/family.json"
COMPONENTS = STEP / "corrected/source_screen/family_components.json"
HIPHO = STEP / "hipho_overlap_audit.json"
WORK = ROOT / "source_selection33_20261217"
PUBLIC = WORK / "public"
RELEASE = Path("experiments/source_selection33")
PINS = {
    BENCH / "registry.json": "339b4ea43a628bafe4d55f133bed69201e5d6ddaacd37ab5cb1084126a4c648a",
    BENCH / "public.json": "779d221d96132fdbd3d370fa3c29a79d54a37ef67a0720eb06b6bae59b27db9a",
    SOURCE: "6e01f87d9d9f9bce753a04ed719378876627e3f53e4d3b4a28387663ccf6a6f7",
    SCOPE: "5c92fb9b0ccf1378f3d7cff17a3bad94f7569d8e39e84e04ee149ade5f882adf",
    SCREEN: "a77469057d389940c0ac99a531df1ce29cb650b474b513f45cb264e19409ad42",
    COMPONENTS: "57d4296ea30bcfef3d37e4ca176e50a7d1b69fd1b7876298efb43890fe04feff",
    HIPHO: "7da3aef051672584a464a52a0edebb6be08da2f7e808bcdfc4e58da6f9c6bf2d",
}
WATER = ("1c57bf42e510e071933c3ce56837a13800a700fe0b480d0f105a192041ee173f",
         "6f885c90442ac17e1d918c4b0bd04b6db51dc7d068b3fcc43ca3f9f0754d310b")
SEEDS = list(range(20261217, 20261222))
BUDGETS = [6, 12, 24]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        require(read(path) == obj, f"Frozen file differs: {path}")
    else:
        with path.open("x") as stream:
            json.dump(obj, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")


def text(row):
    return "\n".join(v for v in [row.get("context"), row["question"]] if v)


def stems():
    for path, expected in PINS.items():
        require(sha(path) == expected, f"Source drift: {path}")
    population = {r["id"]: text(r) for r in read(SOURCE)}
    registry = read(BENCH / "registry.json")
    ids = registry["cohorts"]["fixed33"]
    questions = read(BENCH / "public.json")
    targets = {f"T{i:02}": text(questions[s]) for i, s in enumerate(ids, 1)}
    require(len(population) == 1952 and len(targets) == len(set(ids)) == 33, "Population")
    require(not set(population).intersection(questions), "Overlapping IDs")
    return population, targets


def screen(population, targets):
    scope = read(SCOPE)
    hipho = read(HIPHO)["question_references"]
    references = {r["id"]: text(r) for r in scope["heldout"] + hipho}
    require(len(hipho) == 128 and len(references) == 936 and set(targets.values()) <= set(references.values()),
            "Missing isolation reference")
    family = {s: row["id"] for row in read(COMPONENTS)["components"] for s in row["members"]}
    reserved = {i.split(":", 1)[1] for i in references if i.startswith("reserve:")}
    require(set(population) <= set(scope["registered"]) and
            not {family[s] for s in population} & {family[s] for s in reserved}, "Reserved family")
    ordered = sorted(references)
    rows = [dict(id=i, question=references[i]) for i in ordered]
    guard = FamilyScreen(rows)
    scores = similar_stems([references[i] for i in ordered], list(population.values()))
    flags = defaultdict(list)
    for sid in read(SCREEN)["excluded"]:
        flags[sid].append("previous_mask")
    for sid in WATER:
        flags[sid].append("water_jet_parent")
    flags["bc218abd11635b0e9da0148f57de2a913438fd422414c4c5d7f0af275853b3c5"].append(
        "dielectric_withdrawal_variant/step:cl_270_195010")
    for (sid, stem), close in zip(population.items(), scores, strict=True):
        for hit in guard.matches(dict(id=sid, question=stem)):
            flags[sid].append(hit["reason"] + "/" + hit["heldout_id"])
        for j, score in close:
            flags[sid].append(f"lexical/{ordered[j]}/{score:.6f}")
    blocked = {family[s] for s in flags}
    keep = {s: family[s] for s in population if family[s] not in blocked}
    excluded = {s: family[s] for s in population if family[s] in blocked}
    return dict(kept=keep, excluded=excluded, reasons=dict(flags))


STOP = set("""and the are for from through this that where given with without into its there
    figure shown what find determine assume when how which value calculate answer problem
    points point text translated frac sqrt begin end times left right mathrm mathbf mathrm
    vec array cdot circ pi theta alpha gamma beta delta omega sigma approx following only
    has have each other about then exactly being will can may such equal express terms""".split())


def words(stem):
    return [w for w in re.findall(r"[a-z]{3,}", stem.casefold()) if w not in STOP]


def rank(stems_by_id, targets, families):
    """BM25 k1=1.2, b=.75, binary queries; rank separately for each target."""
    docs = {sid: Counter(words(stems_by_id[sid])) for sid in sorted(families)}
    df = Counter(term for doc in docs.values() for term in doc)
    idf = {w: math.log(1 + (len(docs)-n+.5)/(n+.5)) for w, n in df.items()}
    avg = sum(sum(d.values()) for d in docs.values()) / len(docs)
    ranked = {}
    for t, query in targets.items():
        keys = set(words(query))
        scores = {}
        for sid, doc in docs.items():
            k = 1.2 * (.25 + .75 * sum(doc.values()) / avg)
            scores[sid] = round(math.fsum(idf[w] * doc[w] * 2.2 / (doc[w] + k)
                                          for w in keys.intersection(doc)), 8)
        ranked[t] = scores
    return ranked


def shortlist(ranked, families):
    candidates = set()
    for scores in ranked.values():
        used = set()
        for sid in sorted(scores, key=lambda s: (-scores[s], s)):
            if families[sid] not in used:
                candidates.add(sid)
                used.add(families[sid])
                if len(used) == 6:
                    break
    return {f"C{i:03}": sid for i, sid in enumerate(sorted(candidates), 1)}


def random_lists(kept):
    by_family = defaultdict(list)
    for sid, family in kept.items():
        by_family[family].append(sid)
    draws = {}
    for seed in SEEDS:
        chosen = sorted(by_family, key=lambda f: digest([seed, "family", f]))[:max(BUDGETS)]
        draws[str(seed)] = [min(by_family[f], key=lambda s: digest([seed, "source", s])) for f in chosen]
    return draws


def prepare():
    population, targets = stems()
    guard = screen(population, targets)
    kept = guard["kept"]
    scores = rank(population, targets, kept)
    ids = shortlist(scores, kept)
    save(PUBLIC/"targets.json", targets)
    save(WORK/"family_mask.json", guard)
    save(WORK/"candidate_ids.json", ids)
    for i in range(3):
        save(PUBLIC/f"pool{i}.json", {u: population[s] for u, s in list(ids.items())[i::3]})
    random = random_lists(kept)
    order = sorted(targets, key=lambda t: digest(["round", SEEDS[0], t]))
    save(WORK/"design.json", dict(
        versions={str(p): h for p, h in PINS.items()}, budgets=BUDGETS, seeds=SEEDS, random=random,
        needs=digest(read(PUBLIC/"needs.json")), stem_order=order, mask=digest(guard),
        shortlist=digest(ids), targets=digest(targets),
        candidate_pool="Union of top 6 distinct source families per stem by normalized English BM25.",
        ratings="Independent public-only Codex matching. 2 same operational test under compatible conditions, "
                "1 transferable substep with different boundary, 0 otherwise. Unmentioned=0.",
        near="One per target in fixed shuffled order. Max sum of its relation grades, then lexical BM25.",
        cover="Max marginal increase in per-paper mean best relation grades across the 33 targets. "
              "Tie by best single-paper mean, max BM25 then id. Zero marginal fills by remaining near order.",
        leakage="Reject any additional sibling detected before outcome access for all arms; replay the rankings.",
        review="Blind source audits vs all 127 active roots of 33 papers. Correct diagnostic content in the "
               "actual historical audit must distinguish the target error without inventing missing physics. "
               "One source may match many roots. Exclude topic matches, generic warnings, incompatible conditions, "
               "correct fact without a test, and unsupported or ambiguous corrections. Independent second read. "
               "Adjudicate differences before decoding. No re-draw for empty, invalid or uncertain reviews.",
        outcomes="Count distinct papers and (paper,root) pairs, including pure misses separately. "
                 "Random mean and per-seed results. No new F1 estimates."))
    print(len(kept), len(set(kept.values())), len(ids), sha(WORK/"design.json"))


def choose(family, keys, grades, lexical, order, size):
    """Near and joint use identical candidate-by-relation ratings. Each arm spends one slot per family."""
    pool = sorted(grades)
    require(all(len(keys[t]) in (2, 3) for t in order), "Unexpected demand count")
    weights = {k: 6 // len(keys[t]) for t in order for k in keys[t]}
    values = {s: {t: sum(grades[s].get(k, 0) for k in keys[t]) * (6 // len(keys[t]))
                  for t in order} for s in pool}
    near, joint = [], []
    used, covered = set(), {}
    for target in order:
        available = [s for s in pool if family[s] not in used]
        best = min(available, key=lambda s: (-values[s][target], -lexical[target][s], s))
        used.add(family[best])
        near.append(dict(source=best, target=target, score=values[best][target], bm25=lexical[target][best]))
        if len(near) == size:
            break
    used.clear()
    for _ in range(size):
        gain = {s: sum(weights[k] * max(0, v - covered.get(k, 0)) for k, v in grades[s].items())
                for s in pool if family[s] not in used}
        best = min(gain, key=lambda s: (-gain[s], -max(values[s].values()),
                                        -max(lexical[t][s] for t in order), s))
        if not gain[best]:
            best = next(r["source"] for r in near if family[r["source"]] not in used)
        change = {k: v for k, v in grades[best].items() if v > covered.get(k, 0)}
        covered.update(change)
        used.add(family[best])
        joint.append(dict(source=best, gain=gain[best], changed=change))
    return near, joint


def compute():
    population, targets = stems()
    design = read(WORK/"design.json")
    guard = read(WORK/"family_mask.json")
    needs = read(PUBLIC/"needs.json")
    ids = read(WORK/"candidate_ids.json")
    require(sha(WORK/"design.json") == "61ebeb390fcf07445ade947144c028b3da93254b13de9f0bcd13936b03f54d87"
            and digest(ids) == design["shortlist"] and digest(guard) == design["mask"]
            and digest(targets) == design["targets"] and digest(needs) == design["needs"], "Design drift")
    require(set(targets) == set(needs), "Missing needs")
    keys = {t: [f"{t}.{i+1}" for i in range(len(a))] for t, a in needs.items()}
    valid = {k for items in keys.values() for k in items}
    ratings = {}
    for i in range(3):
        batch = read(PUBLIC/f"pool{i}.json")
        part = read(PUBLIC/f"match{i}.json")
        require(batch == {c: population[s] for c, s in list(ids.items())[i::3]}
                and set(part) == set(batch), f"Incomplete match batch {i}")
        for c, item in part.items():
            require(set(item["hits"]) <= valid and item["why"] and set(item["risk"]) <= set(needs)
                    and all(type(v) is int and v in (1, 2) for v in item["hits"].values()), c)
        ratings.update(part)
    original = guard["kept"]
    risk = {c: row["risk"] for c, row in ratings.items() if row["risk"]}
    blocked = {original[ids[c]] for c in risk}
    # Two subquestions of FIGURE 1 Coplanar orbits of three bodies have separate automatic components.
    duplicate = {original[ids["C070"]]: original[ids["C032"]]}
    family = {s: duplicate.get(f, f) for s, f in original.items() if f not in blocked}
    require(len(ids) == len(ratings) and not set(family).intersection(guard["excluded"]), "Mask mismatch")
    grades = {ids[c]: row["hits"] for c, row in ratings.items() if ids[c] in family}
    scores = rank(population, targets, original)
    require(shortlist(scores, original) == ids, "Different candidates")
    near, joint = choose(family, keys, grades, scores, design["stem_order"], max(BUDGETS))
    draws = random_lists(family)
    arms = dict(near=[r["source"] for r in near], joint=[r["source"] for r in joint], **draws)
    for sample in arms.values():
        require(len(sample) == len({family[s] for s in sample}) == max(BUDGETS), "Family collision")
    union = sorted(set().union(*arms.values()), key=lambda s: digest(["audit33", s]))
    return dict(design=sha(WORK/"design.json"), needs=needs, candidates=ids, ratings=ratings,
                risk=risk, blocked=sorted(set(original)-set(family)), merged_components=duplicate,
                source_count=len(family), family_count=len(set(family.values())), families={s: family[s] for s in union},
                random_unchanged=draws == design["random"], order=design["stem_order"], budgets=BUDGETS,
                near_trace=near, joint_trace=joint, arms=arms,
                blind={f"H{i:03}": s for i, s in enumerate(union, 1)})


def freeze():
    data = compute()
    save(RELEASE/"selection.json", data)
    save(RELEASE/"design.json", read(WORK/"design.json"))
    save(RELEASE/"mask.json", {k: v for k, v in read(WORK/"family_mask.json").items() if k != "kept"})
    save(RELEASE/"lock.json", {f: sha(RELEASE/f) for f in ("design.json", "selection.json", "mask.json")})
    print("sealed", sha(RELEASE/"lock.json"), data["source_count"], data["family_count"], len(data["blind"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "freeze", "replay"])
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "freeze":
        freeze()
    else:
        registration = read(RELEASE/"selection.json")
        save(PUBLIC/"needs.json", registration["needs"])
        prepare()
        for i in range(3):
            save(PUBLIC/f"match{i}.json", {k: registration["ratings"][k] for k in read(PUBLIC/f"pool{i}.json")})
        freeze()
