"""Freeze a common family exclusion and the full-reference stores for both historical tests."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import re

from rule_framework.organization_bench99 import prune_catalog
from rule_framework.organization_followup import FamilyScreen
from scripts import rerun_published_tree_checker as historical

vr, require, base = historical.vr, historical.require, historical.BASE
OUT = base / "historical_alignment_1212"
UNIT = base / "full_reference_units"
NAMES = {"case_rag": "cases", "flat_skills": "skills", "rule_tree": "catalog"}


def similar_stems(targets, sources):
    stops = set("the a an to of and in is are with for at on as be by it that from which find if its this when or assume determine figure shown let what how".split())
    bag = []
    df = Counter()
    for stem in [*targets, *sources]:
        words = [w for w in re.findall(r"[a-z]{2,}", stem.lower()) if w not in stops]
        features = Counter(words + [f"{a} {b}" for a, b in zip(words, words[1:])])
        bag.append(features)
        df.update(features.keys())
    postings = defaultdict(list)
    for i, counts in enumerate(bag):
        weights = {k: (1 + math.log(v)) * (1 + math.log((1 + len(bag)) / (1 + df[k])))
                   for k, v in counts.items()}
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1
        if i < len(targets):
            for k, w in weights.items():
                postings[k].append((i, w / norm))
        else:
            scores = Counter()
            for k, w in weights.items():
                for j, ref_weight in postings.get(k, ()):
                    scores[j] += w / norm * ref_weight
            yield [(j, s) for j, s in sorted(scores.items()) if s >= 0.35]


def screen():
    catalog = historical.current_catalog()
    release = vr.read(catalog.parents[1] / "latest_120b_tree.json")
    bundle_file = UNIT / "tree_release_20261211/tree_bundle.json"
    require(vr.sha(catalog) == historical.RELEASE and vr.sha(bundle_file) == release["bundle_sha256"],
            "The current tree or leaf origins changed")
    refs = {}
    for parent, key, filename in [(historical.OLD_STEP, "sample_ids", None),
                                   (historical.OLD_FINAL, "eligible_ids", "pilot_inputs.json")]:
        cfg = vr.read(parent / "plan.json")["configuration"]
        ids = set(cfg[key])
        official = [r for r in vr.read(parent / "inputs.json") if r["id"] in ids]
        require(len(official) == len(ids) == (99 if filename is None else 467), "Test population changed")
        for row in official + (vr.read(parent / filename) if filename else cfg["controls"]):
            sid, stem = row["id"], row["question"]
            require(bool(stem) and refs.get(sid, stem) == stem, "Ambiguous test stem")
            refs[sid] = stem
    ordered = sorted(refs)
    guard = FamilyScreen([dict(id=s, question=refs[s]) for s in ordered])
    rows = vr.read(UNIT / "construction/inputs.json")
    require(len(rows) == 1952, "Different build population")
    receipt = vr.read(Path("experiments/published_tree_family_audit.json"))["confirmed_delivery"]
    explicit = {receipt["source"]: [receipt["target"]]}
    heldout33 = vr.read(base.parents[1] / "solver_published33_1211/review.json")["excluded_examples"]
    for sid in heldout33:
        explicit.setdefault(sid, [])
    require(receipt["target"] in refs and set(explicit) <= {r["id"] for r in rows},
            "Unbound reviewed source")

    # Conservative word n-gram screen catches translated units or rewritten minor conditions.
    # The same training-source mask is used for both tests and for all three stores.
    similarities = similar_stems([refs[s] for s in ordered], [r["question"] for r in rows])
    denied = {}
    neighbors = []
    for row, close in zip(rows, similarities, strict=True):
        sid = row["id"]
        hits = guard.matches(row)
        for j, score in close:
            hits.append(dict(heldout_id=ordered[j], reason="word_ngram_family_screen", score=round(score, 6)))
            neighbors.append(dict(source=sid, target=ordered[j], score=round(score, 6)))
        if sid in explicit:
            hits.append(dict(heldout_ids=explicit[sid], reason="previous_semantic_exclusion"))
        if hits:
            denied[sid] = hits
    bundle = vr.read(bundle_file)
    pruned, details = prune_catalog(vr.read(catalog), bundle["provenance"], denied)
    save = historical.final.immutable
    save(OUT / "family.json", dict(source_input=vr.sha(UNIT / "construction/inputs.json"),
         test_stems=vr.digest(refs), catalog=vr.sha(catalog), reviewed_sources=explicit, excluded=denied,
         source_count=len(rows), lexical_candidates=neighbors, heldout_count=len(refs), tree_edits=details))
    save(OUT / "catalog.json", pruned)
    acceptance = vr.read(UNIT / "libraries/rag_source_acceptance.json")
    require(acceptance["passed"] and vr.sha(UNIT / "libraries/cases.json") == acceptance["cases_sha256"]
            and acceptance["delivery_sha256"] == release["source_delivery_sha256"], "RAG release changed")
    filter_flat("cases", UNIT / "libraries/cases.json")


def filter_flat(name, file):
    excluded = set(vr.read(OUT / "family.json")["excluded"])
    docs = vr.read(file)
    require(all(r["source_ids"] for r in docs), "Document lacks source identity")
    kept = [r for r in docs if not excluded.intersection(r["source_ids"])]
    historical.final.immutable(OUT / (name + ".json"), kept)
    historical.final.immutable(OUT / (name + "_receipt.json"), dict(original=vr.sha(file),
          family=vr.sha(OUT / "family.json"), original_count=len(docs), retained_count=len(kept),
          retained=vr.sha(OUT / (name + ".json"))))


def skills():
    directory = base / "aligned_libraries_1212"
    result = vr.read(directory / "acceptance.json")
    source = directory / "materials/skills.json"
    require(result["passed"] and result["completed_cases"] == 989 and vr.sha(source) == result["skills"]
            and vr.read(OUT / "cases_receipt.json")["original"] == result["cases"], "Wrong skill release")
    filter_flat("skills", source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "skills"))
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    sig = vr.digest([vr.sha(Path(__file__)), historical.RELEASE, args.stage])
    historical.runtime.detached(OUT / args.stage, args.attempt, sig,
          lambda _: (screen if args.stage == "screen" else skills)(), args.confirm)
