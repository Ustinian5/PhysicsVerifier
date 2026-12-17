"""Count reuse in existing studies. Does not rank questions, build a library or score a checker."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from rule_framework.current_120b_tree import current_catalog
from rule_framework.verified_resume import read, sha

STEP = Path("results/qwen30b_step_verifier")
BLIND = STEP / "english_blind_verifier"
SOURCE = BLIND / "full_reference_units"
HISTORY = BLIND / "question_retrieval_relevance"
EXPERIMENTS = Path("experiments")


def check(test, message):
    if not test:
        raise ValueError(message)


def source_counts(screen):
    """Keep the two historical source screens separate. Neither approves new training data."""
    components = STEP / "corrected/source_screen/family_components.json"
    check(sha(components) == "57d4296ea30bcfef3d37e4ca176e50a7d1b69fd1b7876298efb43890fe04feff",
          "Different source components")
    family = {i: c["id"] for c in read(components)["components"] for i in c["members"]}
    inputs = {r["id"] for r in read(SOURCE / "construction/inputs.json")}
    cases = {i for r in read(SOURCE / "libraries/cases.json") for i in r["source_ids"]}
    omitted = set(screen["excluded"])
    initial = cases - set(read(HISTORY / "registration.json")["exclusions"])
    check(omitted <= inputs and cases <= inputs and len(inputs) == screen["source_count"]
          and initial == set(read(HISTORY / "judge_inputs.json")["aliases"].values()), "Different pool")
    retained = inputs - omitted
    return dict(raw_sources=len(inputs), later_exclusions=len(omitted), remaining=len(retained),
                automatic_components=len({family[i] for i in retained}), components_sha256=sha(components),
                initial_case_sources=len(initial), later_case_sources=len(cases & retained),
                common_case_sources=len(initial & retained))


def question_pairs(screen):
    """Preserve the Dec 3 sensitivity sample, and flag later exclusions without re-ranking."""
    h = HISTORY
    registration, report = read(h / "registration.json"), read(h / "family_sensitivity.json")
    check(sha(h / "registration.json") == read(h / "readout.json")["registration"]
          == "1bbf057f6df2c1ef8fd020d3c371d1abde1a5fe8195eccbc6b26c1affeb0c011"
          and sha(h / "judge_inputs.json") == registration["judge_inputs"]
          and sha(h / "public.json") == registration["public"]
          and sha(SOURCE / "libraries/cases.json") == registration["release"]
          and report["omitted"] == ["trainphysics_7354"], "Different problem-retrieval archive")
    ids = read(h / "judge_inputs.json")["aliases"]
    targets = set(registration["target_order"]) - set(report["omitted"])
    fingerprints = dict(bm25=read(h / "plan.json")["bm25"], model=read(h / "verification.json")["model"],
                        model_dedup=read(h / "deduplicated/verification.json")["ranked"])
    result = {}
    for method in ("bm25", "model", "model_dedup"):
        path = h / (method + ".json")
        check(sha(path) == fingerprints[method], "Not the original ranking")
        ranking = read(path)
        check(set(ranking) == set(registration["target_order"])
              and all(len(set(x)) == len(x) == 3 for x in ranking.values()), "Ranking changed")
        pairs = [(t, ids[a], read(h / "labels" / t / (a + ".json"))) for t in targets for a in ranking[t]]
        saved = report["totals"][method]
        counts = dict(returned=len(pairs))
        for attr in ("related", "useful"):
            counts[attr] = sum(int(v[attr]) for _, _, v in pairs)
            counts[attr + "_hit"] = len({t for t, _, v in pairs if v[attr]})
            counts[attr + "_first"] = sum(int(v[attr]) for t, s, v in pairs if ids[ranking[t][0]] == s)
        check(all(saved[key] == n for key, n in counts.items()), "Blind ratings and summary disagree")
        eligible = [(t, s, v) for t, s, v in pairs if s not in screen["excluded"]]
        result[method] = dict(**counts, sources=len({s for _, s, _ in pairs}),
                              later_excluded_pairs=len(pairs)-len(eligible),
                              useful_targets_without_these_pairs=len({t for t, _, v in eligible if v["useful"]}))
    return dict(targets=len(targets), candidates=len(ids), ratings=registration["gpt_model"],
                sensitivity_sha256=sha(h / "family_sensitivity.json"), methods=result)


def expert_positions():
    """Count verified position associations, never downstream diagnosis labels or hits."""
    links = EXPERIMENTS / "multi_position33_links.json"
    records = read(links)["rows"]
    public = Path("results/auto_position33_20261215/public.json")
    check(sha(links) == "a2201cc2a10e1a5f42eea4d357fe9d136f648bf6bc6a166db004467ec190bdaf"
          and sha(public) == "e2f89d54ad755309baf8ad9e3aa3726dffbf5b82713db246b08273ce601c2d41",
          "Expected corrected paper 27 and the matching rule bundles")
    positions, papers, deliveries = [], defaultdict(set), []
    for row, sent in zip(records, read(public), strict=True):
        shown = [r for r in row["rules"].values() if r["shown"]]
        assigned = Counter(r for p in row["positions"] for r in p["ids"])
        check(row["id"] == sent["id"] and row["i"] == sent["i"]
              and Counter(r["id"] for r in shown) == Counter(r["id"] for r in sent["public"]["Reference material"])
              and assigned == Counter(r["id"] for r in shown if r["linked"]), "Different position binding")
        deliveries.extend(r["id"] for r in shown)
        for rid in assigned:
            papers[rid].add(row["id"])
        positions.extend((row["id"], set(p["ids"])) for p in row["positions"])
    repeated = {rid for rid, group in papers.items() if len(group) >= 2}
    covered = [paper for paper, rules in positions if rules & repeated]
    return dict(source_sha256=sha(links), papers=len(records), deliveries=len(deliveries),
                distinct_sent=len(set(deliveries)), positions=len(positions),
                bindings=sum(len(ids) for _, ids in positions), distinct_bound=len(papers),
                repeated_rules=len(repeated), positions_with_repeat=len(covered),
                papers_with_repeat=len(set(covered)), single_use_only_positions=len(positions)-len(covered))


def routing(archive, screen, catalog):
    """Trace the one cited direct witness per pure miss. The search was not exhaustive."""
    leaves = {r["rule_id"] for d in read(catalog)["domains"] for t in d["topics"] for r in t["rules"]}
    leaves.difference_update(screen["tree_edits"]["excluded_source_leaves"])
    check(len(leaves) == screen["tree_edits"]["kept_leaves"], "Different catalogue screen")
    counts, witnesses = Counter(), defaultdict(set)
    missed = 0
    for paper, case in archive["cases"].items():
        pure_hits = case["outcomes"]["120B"][0][2]
        for rid, item in case["roots"].items():
            if rid in pure_hits:
                continue
            missed += 1
            for field in ("given", "other"):
                if item.get(field, ["N"])[0] == "D":
                    leaf = item[field][1]
                    check(leaf in leaves, "Unpublished witness")
                    witnesses[leaf].add(paper)
                    counts["sent" if field == "given" else item["blocked_at"]] += 1
                    break
    check(counts == Counter(archive["summary"]["120B"]["missed_witness_blocked_at"],
                            sent=archive["summary"]["120B"]["direct_delivery_on_misses"]["sent"]),
          "Changed route counts")
    return dict(papers=len(archive["cases"]), pure_misses=missed, direct=sum(counts.values()),
                distinct_witnesses=len(witnesses), repeated_witnesses=sum(len(v) > 1 for v in witnesses.values()),
                routing=counts)


def summary():
    coverage = EXPERIMENTS / "rule_tree_coverage_99.json"
    check(sha(coverage) == "1f23414a224bd42a3535d13bfe0f951db9175381a05046dd317a2a272c5f5ebb",
          "Not the December 13 coverage review")
    archive = read(coverage)
    screen_path = BLIND / "rule_coverage_20261213/in/historical_alignment_1212/family.json"
    screen = read(screen_path)
    binding = archive["source_sha256"]
    catalog = current_catalog()
    check(sha(catalog) == screen["catalog"] == binding["published_catalog"]
          and sha(screen_path) == binding["historical_alignment_1212/family.json"]
          and sha(SOURCE / "construction/inputs.json") == screen["source_input"], "Different source release")
    return dict(scope="Retrospective counts only. Separate cohorts, no new retrieval or F1.",
                catalog=screen["catalog"], screen=sha(screen_path), coverage=sha(coverage),
                historical_pools=source_counts(screen),
                question_retrieval=question_pairs(screen), expert_position_links=expert_positions(),
                local_tree=routing(archive, screen, catalog))


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, sort_keys=True))
