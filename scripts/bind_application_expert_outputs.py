"""Bind isolated Astra agent answers to original author payloads and the native normalization."""
import json
from pathlib import Path

from scripts import inventory_application_expert_sources as inventory

tree, vr, require = inventory.tree, inventory.vr, inventory.require
ROOT = inventory.ROOT


def bind():
    data = vr.read(ROOT / "sources.json")
    taxonomy = vr.read(tree.history / "full_reference_units/construction/taxonomy.json")
    releases = {}
    for sid, record in data["recovered"].items():
        releases[sid] = dict(record, transport="archived expert API", source_status="archived")
    for n, (sid, spec) in enumerate(sorted(data["missing"].items()), 1):
        if sid in releases:
            require(not releases[sid]["rules"], "Archived usable source classified as unavailable")
            continue
        folder = ROOT / "authoring" / f"source{n:02d}"
        body = spec["request"]
        packet = vr.read(folder / "packet.json")
        require(vr.digest(body) == spec["request_sha256"] and
                packet == {k: body[k] for k in ("input", "instructions")}
                and body["model"] == "gpt-6.2-astra" and body["reasoning"] == {"effort": "medium"},
                "Author request or scientific prompt changed")
        payload = json.loads(body["input"][0]["content"])
        require(payload["sample_id"] == sid, "Another source was sent to author")
        file = folder / "response.json"
        authored = vr.read(file)
        value = tree.original.prior.full.author.extraction.normalize_120b_experience(authored,
                sample=dict(id=sid, question=payload["question"],
                            prediction="".join(line["text"] for line in payload["prediction_lines"])),
                taxonomy=taxonomy, max_rules_per_sample=payload["max_rules_per_sample"], legacy_symbolic=False)
        releases[sid] = dict(request=spec["request_sha256"], response=vr.digest(authored),
             raw_file=str(file.relative_to(ROOT)), raw_sha256=vr.sha(file), visible_packet_sha256=vr.sha(folder / "packet.json"),
             author_model=body["model"], reasoning_effort="medium", agent_task=f"author_source{n:02d}",
             transport="Codex isolated subagent; scientific instructions and source payload copied verbatim",
             source_status="single_new_first_pass", historical_submission=payload, review=value["semantic_audit"],
             rules=[tree.original.prior.rules([r]) for r in value["experience_rules"]])
    require(set(releases) == {b["original_source"] for b in data["bindings"]} and len(releases) == 13,
            "Source ledger incomplete")
    tree.old.save(ROOT / "expert_release.json", dict(inventory=vr.sha(ROOT / "sources.json"),
            bindings=data["bindings"], sources=releases, new_author_passes=sum(
                r["source_status"] == "single_new_first_pass" for r in releases.values())))


if __name__ == "__main__":
    tree.solver.check_host()
    bind()
