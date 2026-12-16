"""Compare two contexts for the 288 frozen proposals on the original eight arms."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import attribution_claims33 as prior, context33_policy as policy, score_context33 as scoring

run, require, write = prior.run, prior.require, prior.base.write
NAME = "local_judge33_context_20261216"
ROOT = Path("results") / NAME
ORIGINAL = "53013102e2b84225c876230f52a99c03617eca9123fa8e18981c03de1bdc09d3"
MAPPING = "d376688228a553c4eb66a2274f9d97fa516e0e761ad35b4769201c5ee4e9e9a2"
HISTORY = "a85e71a4fef5e6101df1909559d54c832a5065351884698660cb62c5de49d47e"
VALUES = "f0e464fc76a1c361766c0f6b012c3ab419455592e3c2dfceb2a17130788d1945"


def study(out, prepare=False):
    parent = out.parent / run.NAME
    prev = parent / "attribution"
    require(sha(parent/"freeze.json") == prior.strict.MAIN and sha(prev/"freeze.json") == ORIGINAL
            and sha(parent/"parent.json") == run.PARENT, "Wrong version of the frozen comparison")
    rows, panel, _ = run.verify(parent)
    if prepare:
        write(out/"cards.json", read(out.parent/run.base.NAME/"cards.json"))
    cards = read(out/"cards.json")
    frozen = read(prev/"freeze.json")
    checks = read(prev/"questions.json")
    ballots = read(parent/"answers.json")
    spec = frozen["panels"]["main"]
    require(digest(cards) == read(parent/"parent.json")["cards"] and digest(checks) == frozen["questions"]
            and digest(ballots) == spec["input"], "Changed evidence or first pass")
    initial, ties = prior.scoring.adjudicate(ballots)
    first = initial["vote"]
    candidates, old = prior.targeted(rows, panel, first, checks)
    require(digest(candidates) == spec["mapping"] == MAPPING and sorted(old) == spec["requests"]
            and len(old) == 288 and len(ties) == 1, "Wrong frozen candidate set")
    require(sha(prev/"values.json") == VALUES and digest(read(prev/"main.json")) == HISTORY
            and prior.resolve(rows, panel, first, candidates, read(prev/"values.json")) == read(prev/"main.json"),
            "Cannot reproduce prior decisions")
    require(sha(parent/"control.json") == "e4de7d83db453d1a52c2746dd7003adc66135c4ba3ebf6a790cdfb1e20bb8ad7",
            "Different blind reference file")
    links, jobs = policy.tasks(rows, panel, cards, checks, candidates)
    require(len(rows) == 33 and sum(len(r["roots"]) for r in rows) == 127 and len(candidates) == 297
            and sum(bool(v) for v in candidates.values()) == 234 and len(panel["groups"]) == 264
            and sum(len(g["keys"]) for g in panel["groups"]) == 327 and
            len(jobs) == len({t[4] for t in jobs}) == 576, "Incomplete schedule")
    cfg = dict(frozen["model"], protocol="fixed33_context_v1", instruction=policy.PROMPT,
               implementation=sha(policy.__file__), calls_per_candidate_per_view=1)
    cfg.pop("calls_per_unique_diagnosis")
    require(cfg["serving"] == run.CONFIG and cfg["fixed_harmony_date"] == "2026-11-03" and
            cfg["max_tokens"] == 4096 and cfg["reasoning_effort"] == "medium" and
            cfg["temperature"] == 0 and cfg["top_p"] == 1, "Unexpected model settings")
    plan = dict(parent=prior.strict.MAIN, attribution=ORIGINAL, history=HISTORY, mapping=MAPPING,
                cards=digest(cards), links=digest(links), control=prior.scoring.CONTROL, model=cfg,
                schedule=[[t[0], t[1], t[4]] for t in jobs], seed=run.base.SEED,
                study=run.read_plan_rules(), execution=sha(__file__), scoring=sha(scoring.__file__),
                primary="full minus local on 297 diagnoses", baseline="prior attribution",
                code={m.__name__: sha(m.__file__) for m in (
                    run, run.base, prior, prior.scoring, scoring.stats, run.transport, run.server)})
    if prepare:
        write(out/"freeze.json", plan)
    require(read(out/"freeze.json") == plan, "Change in protocol, implementation or inputs")
    return rows, panel, first, links, jobs, cfg


def infer(out, folder, on13, signature, jobs, cfg):
    import httpx
    todo = [t for t in jobs if not (out/"judgments"/t[4]/"result.json").exists()]
    if not todo:
        return
    snap = run.server.host.resources()
    if not on13:
        snap["gpus"] = [g for g in snap["gpus"] if int(g[0]) in (4, 5, 6, 7)]
    device = run.server.host.idle_card(snap)
    require(device is not None, "No free GPU")
    path, ctx = run.start(folder, on13, int(device[0]), out/"STOP", signature)
    tok = run.Tokenizer(path)
    # Validate every actual payload before serving the first request. Never truncate a proof.
    sizes = [len(tok.encode(tok.apply_chat_template(t[3], tokenize=False, add_generation_prompt=True,
                 reasoning_effort=cfg["reasoning_effort"]), add_special_tokens=False)) for t in jobs]
    require(max(sizes) + cfg["max_tokens"] <= cfg["limits"]["context_window"], "Prompt too long")
    write(folder/"lengths.json", sizes)
    n = len(jobs) - len(todo)
    with ctx as endpoint, httpx.Client(trust_env=False) as client, ThreadPoolExecutor(run.WORKERS) as pool:
        pending = {pool.submit(run.request, out, t, cfg, endpoint, client, tok) for t in todo}
        try:
            for future in as_completed(pending):
                future.result()
                n += 1
                atomic(out/"progress.json", dict(completed=n, total=len(jobs), unix=time.time()))
                if n == 1 or n % 25 == 0 or n == len(jobs):
                    print(n, "/", len(jobs), flush=True)
        except BaseException:
            for future in pending:
                future.cancel()
            raise


def summarize(out, data, values):
    rows, panel, first, links, jobs, cfg = data
    parent = out.parent/run.NAME
    require(set(values) == {t[4] for t in jobs}, "Missing or extra requests")
    decisions = {view: policy.resolve(rows, panel, first, mapping, values)
                 for view, mapping in links.items()}
    for view, ratings in decisions.items():
        write(out/(view+".json"), ratings)
    decisions["prior"] = read(parent/"attribution/main.json")
    control = read(parent/"control.json")
    require(digest(control) == prior.scoring.CONTROL and digest(decisions["prior"]) == HISTORY,
            "Changed prior or reference")
    summary = scoring.score(rows, panel, read(parent/"freeze.json"), control, decisions)
    counts = {}
    for view, mapping in links.items():
        items = [values[h] for d in mapping.values() for h in d.values()]
        counts[view] = {field: dict(Counter(v.get(field, "invalid") for v in items))
                        for field in ("decision", "target", "coverage", "soundness")}
    return dict(summary, freeze=sha(out/"freeze.json"), values=digest(values), diagnostics=counts)


def execute(out, data, folder, on13, signature):
    jobs, cfg = data[-2:]
    infer(out, folder, on13, signature, jobs, cfg)
    values = {t[4]: run.request(out, t, cfg) for t in jobs}
    write(out/"values.json", values)
    write(out/"summary.json", summarize(out, data, values))
    write(folder/"replay.json", dict(summary=sha(out/"summary.json"), freeze=signature))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "confirm", "replay"))
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        study(ROOT, True)
        print(sha(ROOT/"freeze.json"))
        return
    if args.action == "replay":
        # Offline equality check, only after the server has saved the official result.
        require(summarize(ROOT, study(ROOT), read(ROOT/"values.json")) == read(ROOT/"summary.json"),
                "Replay mismatch")
        print(sha(ROOT/"summary.json"))
        return
    location, on13, check = run.model.host()
    out = location.parent/NAME
    data = study(out)
    signature = sha(out/"freeze.json")
    if args.action == "verify":
        check()
        print(len(data[-2]), signature)
        return
    run.runner.detached(out, args.attempt, signature, lambda f: execute(out, data, f, on13, signature),
                        args.action == "confirm", check_host=check)


if __name__ == "__main__":
    main()
