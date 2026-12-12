"""Recover full-reference expert first reviews for the 16/8 cohorts, without calling any model."""
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_paired_tree_candidates as paired

tree, vr, require = paired.tree, paired.vr, paired.require
ROOT = tree.history / "application_source_alignment_1212"


def inventory():
    previous = tree.history / "expert_rules_application_20261209"
    native = tree.history / "native_final_experience_20261210"
    applications = vr.read(previous / "source_audit.json")
    public = vr.read(previous / "public.json")
    subset = vr.read(native / "candidate_materials.json")
    panel = vr.read(tree.old.OUT / "plan.json")
    require(len(applications) == len(public) == 16 and len(subset) == 8 and set(subset) <= public.keys()
            and vr.sha(tree.old.OUT / "plan.json") == tree.PARENT, "Wrong application panels")
    source_ids = {r["source"] for r in applications}
    unit = tree.history / "full_reference_units/construction"
    captured = {}
    normalize = tree.normalize_expert

    def capture(response, body, taxonomy):
        value = normalize(response, body, taxonomy)
        import json
        payload = json.loads(body["input"][0]["content"])
        sid = payload["sample_id"]
        captured[sid] = dict(request=vr.digest(body), response=vr.digest(response),
             rules=[tree.original.prior.rules([rule]) for rule in value["experience_rules"]],
             historical_submission=payload, review=value["semantic_audit"])
        return value

    with patch.object(tree, "normalize_expert", capture):
        _, skipped = tree.expert_bank(source_ids)
    missing = {}
    for sid in sorted(source_ids):
        ev = unit / "experiences" / (sid + ".json")
        body, _ = tree.author_request(ev, unit, sid)
        if not captured.get(sid, {}).get("rules"):
            missing[sid] = dict(request=body, request_sha256=vr.digest(body), production=vr.sha(ev),
                                existing=skipped.get(sid, "no nonempty full-reference expert candidate recovered"))
        else:
            require(captured[sid]["request"] == vr.digest(body), "Recovered another author prompt")
    links = []
    for entry in applications:
        sid, idx = entry["id"], entry["solver_index"]
        matches = [q for q in panel["rows"] if q["index"] == idx and
                   q["messages"][-1]["content"].strip() == public[sid]["question"].strip()]
        require(len(matches) == 1 and (sid not in subset or
                subset[sid]["rag_view"]["historical_source_id"] == entry["source"]), "Ambiguous application binding")
        links.append(dict(id=sid, index=idx, original_source=entry["source"], native_subset=sid in subset))
    tree.old.save(ROOT / "sources.json", dict(panel=tree.PARENT, old_sources=vr.sha(previous / "source_audit.json"),
                 old_native=vr.sha(native / "candidate_materials.json"), bindings=links,
                 recovered=captured, missing=missing, new_author_calls=0))


if __name__ == "__main__":
    tree.solver.check_host()
    inventory()
