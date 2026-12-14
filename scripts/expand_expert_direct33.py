"""Add isolated, full-reference Astra first reviews to the fixed expert candidate pool.

No network access. Validate original author packets, sample identities, source
lines and label hashes before assigning a candidate number to a verbatim rule.
"""
import json
from pathlib import Path

from rule_framework.current_120b_tree import current_catalog
from rule_framework.verified_resume import digest, read, sha
from scripts import rerun_fixed33_reference_tree as tree

ROOT = Path("results")
BASE = ROOT / "solver_published33_1211/final_bank.json"
EXTRA = ROOT / "application_source_alignment_1212"
BLIND = ROOT / "qwen30b_step_verifier/english_blind_verifier"
CONSTRUCTION = BLIND / "full_reference_units/construction"
WORK = ROOT / "expert_direct33_20261214"
require = tree.require


def normalize(folder, sample, taxonomy, prior=None):
    packet = read(folder / "packet.json")
    body = dict(**packet, model="gpt-6.2-astra", reasoning={"effort": "medium"},
                tools=[], stream=True, store=False, max_output_tokens=16384)
    user, = body["input"]
    payload = json.loads(user["content"])
    sid = sample["id"]
    ref = sample["official_reference"]
    require(digest(packet["instructions"]) == tree.rag.PROMPT and user["role"] == "user"
            and payload["sample_id"] == sid and payload["question"] == sample["question"]
            and payload["max_rules_per_sample"] == 2
            and "".join(x["text"] for x in payload["prediction_lines"]) == sample["prediction"]
            and payload[tree.original.OFFICIAL[0]] and payload[tree.original.OFFICIAL[1]]
            and payload["Official exam reference answer for the current problem"] == ref["label"]
            and payload["Marking criteria from the construction problem source"] == ref["marking"],
            "Source or scientific prompt changed " + sid)
    raw = read(folder / "response.json")
    request = digest(body)
    if prior is None:
        receipt = read(folder / "receipt.json")
        require(receipt["sha"] == request and receipt["evidence"]["sha256"], "Unbound receipt")
    else:
        require(request == prior["request"] and prior["author_model"] == body["model"]
                and digest(raw) == prior["response"] and prior["raw_sha256"] == sha(folder / "response.json"),
                "Archived review changed")
    value = tree.original.prior.full.author.extraction.normalize_120b_experience(
        raw, sample=sample, taxonomy=taxonomy, max_rules_per_sample=2, legacy_symbolic=False)
    texts = [tree.original.prior.rules([item]) for item in value["experience_rules"]]
    if prior is not None:
        require(texts == prior["rules"], "Rule text differs from original review")
    records = [dict(id=f"{sid}.{i}", sources=[sid], request=request, response=digest(raw),
                    official={k: digest(payload[k]) for k in tree.original.OFFICIAL}, text=text)
               for i, text in enumerate(texts)]
    provenance = dict(directory=str(folder), request=request, packet=sha(folder / "packet.json"),
                      response=sha(folder / "response.json"), source=sid, count=len(records))
    if prior is None:
        provenance.update(production=receipt, task="author" + folder.name)
    return records, provenance


def expand():
    source_file = CONSTRUCTION / "inputs.json"
    bundle = CONSTRUCTION.parent / "tree_release_20261211/tree_bundle.json"
    catalogue = current_catalog()
    require(sha(bundle) == read(catalogue.parents[1] / "latest_120b_tree.json")["bundle_sha256"],
            "Unexpected source taxonomy")
    taxonomy = read(bundle)["taxonomy"]
    original = read(source_file)
    sources = {s["id"]: s for s in original}
    existing = read(BASE)["treeexpert"]
    rules = list(existing)
    blocked = (set(read(BLIND / "gold_principle_trial/source_isolation_exclusions.json"))
               | set(read(BASE.parent / "review.json")["excluded_examples"])
               | {z["sources"][0] for z in rules})
    receipts = []
    for sid, item in sorted(read(EXTRA / "expert_release.json")["sources"].items()):
        if not item["rules"] or sid in blocked:
            continue
        batch, proof = normalize((EXTRA / item["raw_file"]).parent, sources[sid], taxonomy, item)
        rules.extend(batch)
        receipts.append(proof)
        blocked.add(sid)
    require(len(rules) == 167 and len(receipts) == 10, "Incomplete existing expert reviews")
    paths = sorted((WORK / "authoring").glob("*/response.json"), key=lambda f: int(f.parent.name))
    for file in paths:
        sample = original[int(file.parent.name) - 1]
        require(sample["id"] not in blocked, "Duplicate or excluded historical source")
        batch, proof = normalize(file.parent, sample, taxonomy)
        rules.extend(batch)
        receipts.append(proof)
        blocked.add(sample["id"])
    require(len({r["id"] for r in rules}) == len(rules), "Duplicate candidate")
    return dict(treeexpert=rules, receipts=receipts, source_inputs=sha(source_file),
                prompt=tree.rag.PROMPT, model="gpt-6.2-astra", effort="medium",
                source_catalog=catalogue.stem, original_bank=sha(BASE),
                archived=sha(EXTRA / "expert_release.json"), new_reviews=len(paths))


if __name__ == "__main__":
    bank = expand()
    tree.old.save(WORK / "bank.json", bank)
    print(len(bank["treeexpert"]), bank["new_reviews"])
