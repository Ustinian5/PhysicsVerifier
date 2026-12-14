"""Build sealed, role-specific packets without any previous diagnoses or scores."""
import argparse
import json
from pathlib import Path

from scripts import audit_expert_direct33 as audit, expert_direct33 as parent, expert_guidance33 as study
from rule_framework.verified_resume import digest, read, sha

NAME = "expert_guidance33_20261214"
OLD_FREEZE = "d7db7594ab99ab6101bf0ea9eb6a034431134bd1fd6a82f9df027217863bfe9e"
ROLES = ("author", "review", "locate", "confirm")
require, write = parent.require, parent.write


def parents(root=Path("results")):
    original = root / parent.NAME
    require(sha(original/"freeze.json") == OLD_FREEZE, "Wrong 33-paper source")
    data, stamp = parent.verify(original)
    require(len(data["rows"]) == len(set(stamp["isolation"]["families"])) == 33
            and sum(map(len, data["deliveries"])) == 122, "Missing parent inputs")
    return data


def unique(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "Duplicate JSON key")
    return obj


def answers(folder, entries):
    path = folder / "responses.json"
    results = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    require(isinstance(results, dict) and set(results) == {e["key"] for e in entries}
            and len(entries) == len(results), "Partial response packet " + str(folder))
    return results


def stage(out, data, part, target=None):
    """Process one partition of whole papers. Non-null responses go to a different reader."""
    pairs = [(row, item) for row, items in zip(data["rows"][part-1::3], data["deliveries"][part-1::3],
                                               strict=True) for item in items]
    sources = {study.pair_id(r, t): (r, t) for r, t in pairs}
    require(len(sources) == len(pairs), "Duplicate pairing")
    records = {k: dict(test=None, approved=None, focus=None, confirmed=None) for k in sources}
    receipts = {}
    for role, field in zip(ROLES, ("test", "approved", "focus", "confirmed"), strict=True):
        entries = []
        for k, (row, item) in sources.items():
            v = records[k]
            if role == "author":
                messages = study.author_messages(row, item)
            elif role == "review" and v["test"] is not None:
                messages = study.author_messages(row, item, review=v["test"])
            elif role == "locate" and v["approved"] is True:
                messages = study.locator_messages(row, v["test"])
            elif role == "confirm" and v["focus"] is not None:
                messages = study.locator_messages(row, v["test"], confirm=v["focus"])
            else:
                continue
            entries.append(dict(key=k, messages=messages))
        folder = out / "roles" / role / str(part)
        packet = folder / "packet.json"
        if role == target:
            folder.mkdir(parents=True, exist_ok=True)
            if not packet.exists():
                write(packet, entries)
            require(read(packet) == entries, "Changed role packet")
            print(role, part, len(entries), sha(packet))
            return
        require(read(packet) == entries, "Changed role input " + str(folder))
        responses = answers(folder, entries)
        for k, resp in responses.items():
            if role == "author" and resp is not None:
                study._test(resp)
            if role == "locate" and resp is not None:
                study._offset(sources[k][0]["prediction"], resp)
            if role in ("review", "confirm"):
                require(type(resp) is bool, "Expected boolean approval")
            records[k][field] = resp
        receipts[role] = dict(packet=sha(packet), responses=sha(folder/"responses.json"),
                              total=len(entries), accepted=sum(bool(x) for x in responses.values()))
    return records, receipts


def collect(out, data):
    groups = [stage(out, data, part) for part in (1, 2, 3)]
    records = {k: v for batch, _ in groups for k, v in batch.items()}
    require(len(records) == 122, "Missing pairs")
    return dict(records=records, receipts=[info for _, info in groups], source=OLD_FREEZE,
                roles=digest([study.AUTHOR, study.REVIEW, study.LOCATE, study.CONFIRM]))


def reuse(root):
    """Verify source files, raw replies and both sets of old decisions once, before freezing."""
    old = root / parent.NAME
    data = parents(root)
    folder = old / audit.FOLDER
    parts = [read(folder / str(i) / "decisions.json") for i in (1, 2, 3)]
    details, report = audit.evaluate(old, parts)
    require(report == read(folder / "readout.json") and details == read(folder / "details.json")
            and sha(folder / "readout.json") == "e4523fecf111364f22a6e43876d1a9d0b52f86662fb9b3cbd35f79426f5b2f3c",
            "Independent source scoring changed")
    machine = read(old / "scoring/decisions.json")
    require(sha(old / "scoring/decisions.json") == "946c07dd002a284a931fa9853b5fdd9587c6729aea620ca18b2b79fe663bac83",
            "Old line judgments changed")
    codex = audit.combine(parts, machine)
    require(report["decisions_sha256"] == digest(codex), "Inconsistent old judge inputs")
    publication = read(old / "published_checks.json")
    checks = {(r["id"], r["arm"]): r for r in publication}
    for sid, arm, msg in parent.tasks(data["rows"], data["deliveries"]):
        result = checks.pop((sid, arm))
        path = old / "checks" / arm / sid
        receipt = read(path / "result.json")
        request = read(path / "request.json")["request"]
        raw = read(path / "raw.json")
        require(sha(path / "result.json") == result["sha256"]
                and all(sha(path / Path(f).name) == h for f, h in receipt["files"].items())
                and receipt["input_sha256"] == digest(msg)
                and receipt["effective_input"]["sha256"] == digest(raw["prompt_token_ids"])
                and receipt["resampled"] is False and raw["model"] == request["model"]
                and request == body(msg, parent.base.judge.contract()["model"])
                and (receipt["value"] or []) == result["diagnostics"]
                and result["failed"] == (receipt["status"] == "content_failure"), "Old request drift")
    require(not checks, "Extra old check")
    return dict(data=data, publication=publication, old_machine=machine, old_codex=codex,
                source=dict(freeze=OLD_FREEZE, publication=audit.PUBLISHED, machine=audit.PRIMARY,
                            codex=sha(folder / "readout.json")))


def body(messages, model):
    return dict(model=model, messages=messages, max_tokens=16384, temperature=0, top_p=1,
                stream=False, return_token_ids=True, reasoning_effort="medium")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("part", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    stage(Path("results") / NAME, parents(), args.part, args.role)
