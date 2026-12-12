"""Bind same-question materials to both full-reference first-review receipts."""

import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from rule_framework.current_120b_tree import current_catalog
from scripts import rerun_fixed33_reference_tree as tree

original = tree.original
prior = original.prior
vr, require = tree.vr, tree.require
NAME = "solver_original_expanded_1212"
ROOT = tree.ROOT.parent / NAME
LOCAL = Path("results") / NAME


def group(records, field):
    indexed = defaultdict(list)
    for item in records:
        sources = item[field]
        if len(sources) == 1:
            indexed[sources[0]].append(item)
    return indexed


def prepare_sources():
    tree.solver.check_host()
    root = tree.history / "full_reference_units"
    unit = root / "construction"
    bank_path = tree.ROOT / "final_bank.json"
    bundle_path = root / "libraries/tree_bundle.json"
    catalog = current_catalog()
    bank = vr.read(bank_path)
    require(bank["catalog"] == vr.sha(catalog), "Unexpected reference profile")
    experts = group(bank["treeexpert"], "sources")
    candidates = group(vr.read(bundle_path)["rules"], "sample_ids")
    taxonomy = vr.read(unit / "taxonomy.json")
    exclusions = vr.read(tree.history / "gold_principle_trial/source_isolation_exclusions.json")
    corpus = {r["id"]: r for r in vr.read(unit / "inputs.json")}
    source_records = {}
    for sid in sorted((experts.keys() & candidates.keys()) - exclusions.keys()):
        path = unit / "experiences" / (sid + ".json")
        record = vr.read(path)
        value = record.get("value") or {}
        if value.get("experience_rules") and len(record["evidence"]) == 1:
            source_records[sid] = record

    packets = {}

    def bind(response, body, taxonomy):
        normalized = normalize(response, body, taxonomy)
        payload = json.loads(body["input"][0]["content"])
        sid = payload["sample_id"]
        if sid not in source_records:
            return normalized
        record = source_records[sid]
        (proof,) = record["evidence"]
        checked_body, checked = tree.author_request(unit / "experiences" / (sid + ".json"), unit, sid)
        require(checked_body == body and checked == payload, sid)
        digests = {k: vr.digest(payload[k]) for k in original.OFFICIAL}
        source = corpus[sid]
        require(
            payload["question"] == source["question"]
            and "".join(line["text"] for line in payload["prediction_lines"]) == source["prediction"]
            and payload[original.OFFICIAL[0]] == source["official_reference"]["label"]
            and payload[original.OFFICIAL[1]] == source["official_reference"]["marking"], sid
        )
        expert_rules = [prior.rules([r]) for r in normalized["experience_rules"]]
        require(
            expert_rules == [item["text"] for item in experts[sid]]
            and all(item["official"] == digests and item["response"] == vr.digest(response)
                    and item["request"] == vr.digest(body) for item in experts[sid]), sid
        )
        leaves = candidates[sid]
        require(sorted(prior.rules([r]) for r in leaves) ==
                sorted(prior.rules([r]) for r in record["value"]["experience_rules"]), sid)
        archive = vr.read(unit / proof["file"])
        production = prior.t.sources.parse_json(archive["response"]["choices"][0]["message"]["content"])
        audit = tree.rag.visible(production["semantic_audit"])
        require(audit == tree.rag.visible(record["value"]["semantic_audit"]), sid)
        expert_audit = tree.rag.normalize(response, body)
        require(expert_audit == tree.rag.visible(normalized["semantic_audit"]), sid)
        packets[sid] = dict(
            submission=payload,
            rag120b=prior.notes(audit), ragexpert=prior.notes(expert_audit),
            rule120b=prior.rules(leaves), treeexpert="\n\n".join(expert_rules),
            receipt=dict(production=proof["sha256"], production_path=proof["file"],
                         expert=vr.digest(response), request=vr.digest(body),
                         official=digests, production_candidates=[r["rule_id"] for r in leaves],
                         expert_candidates=[r["id"] for r in experts[sid]]),
        )
        return normalized

    normalize = tree.normalize_expert
    with patch.object(tree, "normalize_expert", bind):
        _, skipped = tree.expert_bank(set(source_records))
    for sid in sorted(source_records.keys() - packets.keys()):
        directory = tree.ROOT / "supplemental_experts"
        path = directory / "rules" / (sid + ".json")
        require(path.exists(), f"Missing archived expert response for {sid}: {skipped.get(sid)}")
        receipt = vr.read(path)
        (response_file,) = [p for p in (directory / "raw" / sid).glob("*.json")
                            if vr.sha(p) == receipt["receipt"]]
        body, _ = tree.author_request(unit / "experiences" / (sid + ".json"), unit, sid)
        require(receipt["request_hash"] == vr.digest(body), sid)
        bind(vr.read(response_file)["response"], body, taxonomy)
    require(packets.keys() == source_records.keys(), "Incomplete author receipts")
    base = vr.read(prior.ROOT / "plan.json")
    corrected = {r["id"]: r for r in vr.read(original.ROOT / "plan.json")["rows"]}
    for row in base["rows"]:
        sid = row["id"]
        require(all(packets[sid][k] == row[k] for k in tree.rag.ARMS)
                and all(packets[sid][k] == corrected[sid][k] for k in original.ARMS), sid)
    tree.old.save(ROOT / "source_pool.json", dict(
        expert_bank=vr.sha(bank_path), first_review_bundle=vr.sha(bundle_path),
        published_catalog_for_provenance_only=vr.sha(catalog),
        parent=vr.sha(prior.ROOT / "plan.json"), corrected_parent=vr.sha(original.ROOT / "plan.json"),
        sources=packets,
    ))
    print(len(packets), vr.sha(ROOT / "source_pool.json"))


if __name__ == "__main__":
    prepare_sources()
