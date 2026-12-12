"""Recover same-source first-pass candidates for blinded author comparisons, without inference."""
from collections import defaultdict
from pathlib import Path

from scripts import rerun_fixed33_reference_tree as tree
from scripts import run_corrected_extraction as extraction

vr, require, original = tree.vr, tree.require, tree.original
OUT = tree.ROOT.parent / "solver_paired_candidates_1212"


def extra_candidates(source, specification, unit, taxonomy):
    body, payload = tree.author_request(unit / "experiences" / (source + ".json"), unit, source)
    require(body == specification["request"] and vr.digest(body) == specification["request_hash"], source)
    root = tree.ROOT / "supplemental_experts"
    card = vr.read(root / "rules" / (source + ".json"))
    raw, = [p for p in (root / "raw" / source).glob("*.json") if vr.sha(p) == card["receipt"]]
    reply = vr.read(raw)["response"]
    value = tree.normalize_expert(reply, body, taxonomy)
    require(value == card["value"], source)
    return [dict(id=f"{source}.{i}", sources=[source], text=original.prior.rules([c]),
                 request=vr.digest(body), response=vr.digest(reply),
                 official={k: vr.digest(payload[k]) for k in original.OFFICIAL})
            for i, c in enumerate(value["experience_rules"])]


def prepare():
    unit = original.HISTORY / "full_reference_units/construction"
    frozen = vr.read(tree.ROOT / "final_bank.json")
    require(frozen["catalog"] == vr.sha(tree.current_catalog()), "Current release changed")
    _, allowed = tree.catalog_bank()
    archived = {r["id"]: r for r in frozen["treeexpert"]}
    registered = {r["sources"][0] for r in archived.values()}
    extra = vr.read(tree.ROOT / "supplements_v2.json")
    cases = vr.read(original.HISTORY / "expert_rules_application_20261209/source_audit.json")
    exact_old_sources = {c["source"] for c in cases}
    retrieved, skipped = tree.expert_bank((registered | exact_old_sources) - extra.keys())
    taxonomy = vr.read(unit / "taxonomy.json")
    for source in sorted(registered & extra.keys()):
        retrieved.extend(extra_candidates(source, extra[source], unit, taxonomy))
    recovered = {r["id"]: r for r in retrieved}
    require(all(recovered.get(k) == record for k, record in archived.items()), "Expert response changed")
    by_source = defaultdict(list)
    for record in retrieved:
        by_source[record["sources"][0]].append(record)
    references = {r["id"]: r for r in vr.read(unit / "inputs.json")}
    pairs = {}
    for sid, expert in sorted(by_source.items()):
        evidence = unit / "experiences" / (sid + ".json")
        production = vr.read(evidence)
        extraction.verify_review_delivery(unit, references[sid], production)
        if len(production["evidence"]) != 1 or not production["value"]:
            continue
        native = production["value"]["experience_rules"]
        if native and sid in allowed:
            pairs[sid] = dict(question=references[sid]["question"], request=expert[0]["request"],
                              production_receipt=vr.sha(evidence), expert_response=expert[0]["response"],
                              rule120b=[original.prior.rules([v]) for v in native],
                              treeexpert=[r["text"] for r in sorted(expert, key=lambda r: int(r["id"].split(".")[-1]))])
    saved = dict(catalog=frozen["catalog"], candidates=pairs,
                 expert_source_availability={s: s in by_source for s in sorted(exact_old_sources)},
                 no_archived_match={s: skipped.get(s, "no matching archived expert first pass")
                                    for s in sorted(exact_old_sources - by_source.keys())})
    tree.old.save(OUT / "pairs.json", saved)


if __name__ == "__main__":
    tree.solver.check_host()
    prepare()
