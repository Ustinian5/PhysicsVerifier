"""Complete the registered single-pass study after all the historical API reviews are sealed."""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts import resume_single_pass_authors as authors
from scripts import run_single_pass_expert_rag as trial

ORIGINAL = trial.OUT
OUT = ORIGINAL / "complete_cohort"
SPEC = trial.author.REPO / "experiments/single_pass_expert_rag.json"
CODE = (*trial.CODE, Path(__file__))
read, freeze, sha, require = trial.read, trial.freeze, trial.sha, trial.require


def link(dest, original):
    require(original.exists(), "Missing frozen input: " + str(original))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.symlink_to(original, target_is_directory=original.is_dir())
    require(dest.resolve() == original.resolve(), "Conflicting evidence link")


def prepare():
    registration = read(SPEC)["completion_registration"]
    prior = read(ORIGINAL / "eligible_pairs.json")
    labels = authors.OUT / "labels.json"
    proof = read(authors.OUT / "verification.json")
    require(registration["initial_eligible_sha256"] == sha(ORIGINAL / "eligible_pairs.json")
            and registration["complete_labels_sha256"] == proof["labels"] == sha(labels)
            and proof["registered"] == 59 and proof["replayed_from_wire"], "Missing original review evidence")
    locked = {r["target"]:r for r in registration["pairs"]}
    require(all(locked[r["target"]] == r for r in prior["pairs"]), "Existing pair changed")
    for file in ("mechanism_screen.json", "mechanism_reserves.json", "historical_request_keys.json",
                 "historical_request_keys_reserves.json", "archived_source_reviews.json",
                 "archived_source_reviews_reserves.json", "author_reviews"):
        link(OUT / file, ORIGINAL / file)
    freeze(OUT / "eligible_pairs.json", dict(registration,
           screen_sha256=sha(ORIGINAL / "mechanism_screen.json"), reserves_sha256=sha(ORIGINAL / "mechanism_reserves.json")))
    labels_by_source = read(labels)["reviewed"]
    historical = trial.combined("archived_source_reviews")
    def audit(sid, archives):
        row = labels_by_source[sid]
        if sid in archives:
            require(historical[sid]["review"] == row["review"], "Archived review changed")
            return row["review"], historical[sid]["origin"]
        receipt = ORIGINAL / "author_reviews" / (sid + ".json")
        raw = read(receipt)
        require(raw["first_request"] == row["first_request"] and raw["qa_response"] == row["qa_response"]
                and raw["model"] == trial.author.EXPERT and
                (raw.get("review") == row["review"] or row["provenance"] == "backup_api_latex_escape"),
                "Historical review was not verified against the raw response")
        return row["review"], dict(kind=row["provenance"], evidence=sha(receipt), labels=proof["labels"])
    with patch.object(trial, "final_audit", audit):
        trial.prepare()
    public = read(OUT / "public.json")
    banks = read(OUT / "banks.json")
    old_public, old_banks = read(ORIGINAL / "public.json"), read(ORIGINAL / "banks.json")
    for row in prior["pairs"]:
        sid, source = row["target"], row["source"]
        require(public[sid] == old_public[sid] and banks[source] == old_banks[source], "Changed locked input")
        for arm in ("production","expert"):
            link(OUT / "checks" / arm / sid, ORIGINAL / "checks" / arm / sid)
    print("Frozen check inputs:", len(public), "matched papers;", len(old_public), "existing papers", flush=True)


@contextmanager
def reuse_existing_judges():
    original_bind = trial.line.bind
    def bind(out, data, shared):
        cfg, publication, jobs = original_bind(out, data, shared)
        for key in jobs:
            dest = shared / "judgments" / key
            previous = ORIGINAL / "blind_judge" / "judgments" / key
            if not dest.exists() and (previous / "result.json").exists():
                link(dest, previous)
        return cfg, publication, jobs
    with patch.object(trial.line, "bind", bind):
        yield


def evidence():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(trial.study.t.node.host.HOT / "models/gpt-oss-120b", local_files_only=True)
    plan = trial.verify()
    pub, rows, banks, pairs = [read(OUT / (name + ".json")) for name in ("publication","public","banks","pairs")]
    report, counts = {}, {arm:Counter() for arm in ("production","expert")}
    model_calls = 0
    for sid, arms in pub.items():
        report[sid] = {}
        for arm in counts:
            directory = OUT / "checks" / arm / sid
            raw = read(directory / "raw.json")
            case = banks[pairs[sid]["source"]][arm]
            messages = trial.messages(rows[sid], case)
            req = read(directory / "request.json")["request"]
            require(messages == req["messages"] and sha(directory / "raw.json") == arms[arm]["raw_sha256"], "Input mismatch")
            trial.judge.transport.validate_effective_input(raw, tokenizer, plan["date"])
            actual = tokenizer.decode(raw["prompt_token_ids"], skip_special_tokens=False)
            trial.en.verify_visible_users(actual, messages)
            model_calls += not directory.is_symlink()
            refs = []
            for diagnosis in arms[arm]["diagnostics"]:
                quote = diagnosis["evidence"]["quote"].strip()
                student = bool(quote and quote in rows[sid]["prediction"])
                history = bool(quote and quote in case["original_student_solution"])
                review = bool(quote and any(quote in str(val) for val in (
                    case["historical_review"]["summary"], *[vv for e in case["historical_review"]["key_errors"] for vv in e.values() if isinstance(vv,str)])))
                origin = ("both" if history or review else "target_only") if student else ("history_only" if history or review else "no_verbatim_match")
                counts[arm][origin] += 1
                refs.append(dict(quote=quote, origin=origin))
            report[sid][arm] = refs
    freeze(OUT / "quote_sources.json", dict(criterion="Exact quoted substring after trimming boundary whitespace.",
           by_arm={a:dict(v) for a,v in counts.items()}, papers=report))
    result = read(OUT / "readout.json")
    freeze(OUT / "completion.json", dict(plan=sha(OUT / "plan.json"), scoring=sha(OUT / "readout.json"),
           cases=sha(OUT / "quote_sources.json"), historical_labels=sha(authors.OUT / "labels.json"),
           targets=len(rows), roots=result["roots"], reused_pure=len(rows), fresh_material_checks=model_calls,
           reused_material_checks=2*len(rows)-model_calls, fresh_judges=result["judge_unique"]-result["judge_reused"],
           reused_judges=result["judge_reused"], actual_material_inputs_verified=2*len(rows)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare","run","confirm","verify"))
    args = cli.parse_args()
    trial.study.t.node.node()
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(trial, OUT=OUT, CODE=CODE))
        if args.action == "prepare":
            prepare()
        elif args.action == "confirm":
            trial.study.t.p.final.confirm(OUT, sha(OUT / "plan.json"))
        else:
            stack.enter_context(reuse_existing_judges())
            trial.run(offline=args.action == "verify")
            if args.action == "verify":
                evidence()


if __name__ == "__main__":
    main()
