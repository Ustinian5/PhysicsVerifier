"""Score the Gemini direct pilot using the isolated, frozen B1 line judge on node14.

Use the environment in scripts.gemini_direct20. Once signed, run ATTEMPT
detached, then confirm ATTEMPT. The blind packet contains no model IDs,
source conditions or hits. An optional independent review is scored separately.
"""
import collections
import os
import sys
import time
from pathlib import Path

from scripts.gemini_direct20 import ARMS, B1_RESULT, MODEL, NAME, build_direct, require

BASELINE = "pure"
GROUPS = (BASELINE,) + ARMS


def assemble(w, root, panel):
    c = w.c
    parent = w.out / "B1"
    prior = c.read(parent / "readout_receipt.json")
    require(prior["result.json"] == B1_RESULT and all(c.sha(parent / path) == prior[path]
            for path in ("result.json", "gemini.json", "api_judging/scored.json")), "B1 receipt mismatch")
    receipt = c.read(root / "generation.json")
    require(c.sha(root / "pilot.json") == receipt["plan"], "Different direct plan")
    old = {(r["sid"], r["arm"]): r for r in c.read(parent / "gemini.json")}
    pure = {sid: old[sid, BASELINE] for sid in panel["ids"]}
    rows = list(pure.values())
    rawdir = w.api / "B1"
    for t in panel["tasks"]:
        sid, key, arm = t["sid"], t["key"], t["arm"]
        path = root / "checks" / key
        req = c.read(path / "request.json")
        pair = [c.read(rawdir / old[sid, a]["key"] / "request.json") for a in (BASELINE, arm)]
        require(c.digest(req) == t["request"] and req == build_direct(*pair), "Packet drift")
        raw = c.read(path / "raw.json")
        digest = c.sha(path / "raw.json")
        require(digest == receipt["responses"][key] and raw["model"] == MODEL, "Gemini output mismatch")
        rows.append(dict(key=key, sid=sid, arm=arm, rep=0, model="gemini_flash", raw=digest,
                         usage=raw["usage"], seconds=c.read(path / "transport.json")["seconds"], **c.decode(raw)))
    for sid in panel["fallback"]:
        rows.extend(dict(pure[sid], arm=a, from_pure=True) for a in ARMS)
    require(collections.Counter((r["sid"], r["arm"]) for r in rows) ==
            collections.Counter((s, a) for s in panel["ids"] for a in GROUPS), "Unpaired checks")
    c.write(root / "checks.json", rows)
    return rows


def isolate_worker(w, root, panel):
    c = w.c
    parent = w.out
    frozen = w.n.verify()
    require(c.sha(parent / "plan.json") == panel["parent_plan"], "Parent runtime changed")
    for name in ("benchmark.json", "families.json", "judge_config.json"):
        c.write(root / name, c.read(parent / name))
    # Seed an isolated cache. Never append to the parent study's judgments.
    if not (root / "canonical_initial.json").exists():
        c.write(root / "canonical_initial.json", w.n.s.m.c.canonical())
    require(c.read(root / "judge_config.json")["protocol"] == "independent_step_match_120b_lines_v1",
            "Wrong judge")
    source = {**frozen["code"], str(Path(__file__).resolve()): c.sha(__file__)}
    inputs = {name:c.sha(root / name) for name in ("benchmark.json", "families.json", "judge_config.json",
              "canonical_initial.json", "pilot.json", "generation.json", "checks.json")}
    c.write(root / "plan.json", dict(code=source, inputs=inputs, frozen_runtime_sha256=frozen["frozen_runtime_sha256"]))
    w.out = w.n.ROOT = root
    w.n.configure()
    require(w.n.s.m.c.OUT == root, "Grading cache not isolated")
    w.n.verify()


def blind_packets(c, root, rows):
    bench = c.read(root / "benchmark.json")
    packets = {}
    for row in rows:
        sid = row["sid"]
        for d in row["diagnostics"]:
            key = c.digest([NAME, sid, d])
            packets[key] = dict(key=key, diagnosis=d, **{k:bench[sid][k] for k in
                                ("question", "context", "prediction", "gt")})
    c.write(root / "review_blind.json", [packets[k] for k in sorted(packets)])


def totals(w, root, panel, rows, machine):
    import analysis as stats  # Frozen knowledge_use_20261212/analysis.py
    c = w.c
    families = c.read(root / "families.json")
    require(len({families[sid] for sid in panel["ids"]}) == 20, "Family count")
    ids = set(panel["ids"])
    old = {(r["id"], r["arm"]): r for r in c.read(w.base / "knowledge_use_20261212/B1/api_judging/scored.json")}

    def compare(use_ids):
        groups = {a: [v for v in rows if v["id"] in use_ids and v["arm"] == a] for a in GROUPS}
        for r in groups[BASELINE]:
            if machine:
                archive = old[r["id"], BASELINE]
                require((r["published"], stats.root_set(r)) == (archive["published"], stats.root_set(archive)),
                        "Baseline adjudication mismatch")
        matrices = {a:stats.matrix(g, families, use_ids) for a,g in groups.items()}
        contrasts = {a:stats.paired([matrices[a], matrices[BASELINE]]) for a in ARMS}
        stats.holm(contrasts)
        for a in ARMS:
            delta = stats.contrast(groups[a], groups[BASELINE])
            contrasts[a].update(gained=len(delta["gain"]), lost=len(delta["loss"]),
                                extra_unmatched=delta["extra_unmatched"])
        scores = {a:dict(stats.counts(g), failures=sum(r["failed"] for r in g)) for a,g in groups.items()}
        return dict(questions=len(use_ids), scores=scores, vs_pure=contrasts)

    delivered = ids - set(panel["fallback"])
    result = dict(model=MODEL, author="GPT-OSS-120B", tree_catalog_sha256=panel["catalog"],
                  experiment=NAME, pilot_sha256=c.sha(root / "pilot.json"), score_plan_sha256=c.sha(root / "plan.json"),
                  benchmark_human_gold=False, reused_pure=len(ids), new_checks=len(panel["tasks"]),
                  fallback_questions=len(ids - delivered),
                  denominator="All published diagnoses. Distinct matched roots per question.",
                  primary=compare(ids), delivered=compare(delivered))
    if machine:
        result["B1_on_delivered"] = {a:stats.counts([old[sid,a] for sid in delivered])
                                      for a in GROUPS + ("empty",)}
    return result


def review(w, root, panel, decisions):
    """Recompute the same endpoints with anonymous independent rulings only."""
    c = w.c
    blind = {v["key"]:v for v in c.read(root / "review_blind.json")}
    verified = {v["key"]:v for v in decisions}
    require(len(verified) == len(decisions) and set(verified) == set(blind), "Incomplete review")
    for key, v in verified.items():
        options = {r["error_id"] for r in blind[key]["gt"]}
        require(v["reason"].strip() and v["independent"] is True and v["reviewer"].strip()
                and v["disposition"] in ("matched", "unmatched", "unclear") and
                ((v["root_id"] in options) if v["disposition"] == "matched" else v["root_id"] is None),
                "Invalid blinded decision")
    bench, rescored = c.read(root / "benchmark.json"), []
    for row in c.read(root / "checks.json"):
        sid = row["sid"]
        refs = [verified[c.digest([NAME, sid, d])]["root_id"] for d in row["diagnostics"]]
        found = sorted(set(filter(None,refs)))
        rescored.append(dict(id=sid, arm=row["arm"], published=len(refs), hits=len(found),
                             gt=len(bench[sid]["gt"]), matches=[dict(root_id=k) for k in found],
                             failed=row["status"]!="ok"))
    readout = totals(w, root, panel, rescored, False)
    readout.update(reviewed_distinct=len(blind), decisions_sha256=c.digest(decisions))
    c.write(root / "independent_scored.json", rescored)
    c.write(root / "independent_result.json", readout)


def main(action, attempt="1"):
    import worker as w

    os.umask(0o077)
    c, root = w.c, w.base / NAME
    require(os.uname().nodename=="node14" and not sys.flags.optimize, "Wrong runtime")
    panel = c.read(root / "pilot.json")
    if action == "independent":
        review(w, root, panel, c.read(root / "independent.json"))
        return
    folder = root / "judge" / str(int(attempt))
    signature = c.digest([c.sha(root / "pilot.json"), c.sha(__file__)])
    if action == "confirm":
        c.detached(folder, signature, True)
        return
    require(action=="run", "Use run, confirm or independent")
    with c.lock(root / "judge.lock"):
        try:
            c.detached(folder, signature)
            while not (root / "generation.json").exists():
                require(not (root / "STOP").exists(), "Stopped")
                runs = sorted((root / "api").glob("*/exit.json"), key=lambda f:f.stat().st_mtime)
                require(not runs or c.read(runs[-1])["code"]==0, "Generation incomplete")
                w.status(folder, state="awaiting_responses")
                time.sleep(6)
            rows = assemble(w, root, panel)
            isolate_worker(w, root, panel)
            blind_packets(c, root, rows)
            w.status(folder, state="scoring", published=sum(len(x["diagnostics"]) for x in rows))
            w.score(folder, rows)
            details = c.read(folder / "scored.json")
            c.write(root / "result.json", totals(w, root, panel, details, True))
            w.status(folder, state="finished", distinct=len(c.read(root / "review_blind.json")))
        except BaseException as exc:
            c.atomic(folder / "exit.json", dict(code=1, error=type(exc).__name__, unix=time.time()))
            raise
        c.atomic(folder / "exit.json", dict(code=0, unix=time.time()))


if __name__ == "__main__":
    main(*sys.argv[1:])
