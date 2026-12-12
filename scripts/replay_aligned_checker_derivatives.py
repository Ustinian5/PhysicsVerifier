"""Re-evaluate original BM25F and two-reader comparisons against the complete-delivery checks."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts import queue_aligned_historical_checks as queue
from scripts import run_bm25f_checks as bm
from scripts import run_two_level_blind_trial as readers
from scripts import merge_blind_step_diagnoses as merge

run, h, vr, require = queue.run, queue.h, queue.vr, queue.require
save = run.save
ROOT = run.materials.OUT / "derivatives"


def aligned(task, arm):
    return h.BASE / f"aligned_{task}_{arm}_1212"


def view(task):
    old = h.OLD_STEP if task == "step" else h.OLD_FINAL
    dest = ROOT / "views" / old.name
    plans, registered = {}, {}
    for arm in run.ARMS:
        origin = aligned(task, arm)
        win = vr.read(origin / "alignment_result.json")
        require(win["plan"] == vr.sha(origin / "plan.json") and win["result"] == vr.sha(origin / (
                "paired_comparison.json" if task == "step" else "metrics.json")), "Unreleased comparison")
        plans[arm] = win["plan"]
        registered[arm] = win["result"]
        h.paired.link_frozen(dest / "formal" / arm, origin / "formal" / arm)
        name = run.materials.NAMES[arm] + ".json"
        h.paired.link_frozen(dest / name, origin / name)
    h.paired.link_frozen(dest / "inputs.json", old / "inputs.json")
    if task == "step":
        h.paired.link_frozen(dest / "queries", aligned(task, run.ARMS[0]) / "queries")
        h.paired.link_frozen(dest.parent / "step_judge_lines",h.BASE / "step_judge_lines")
    else:
        h.paired.link_frozen(dest / "formal/queries", old / "formal/queries")
        h.paired.link_frozen(dest / "labels_private.json", old / "labels_private.json")
    cfg = dict(vr.read(old / "plan.json")["configuration"],
               reference_token_cap=None, active_sources=plans, source_results=registered,
               family=vr.sha(run.materials.OUT / "family.json"))
    save(dest / "plan.json", dict(configuration=cfg, configuration_sha256=vr.digest(cfg)))
    return dest


@contextmanager
def complete_packets():
    native = run.step.base.p.reference_packet
    def make(*args, **kwargs):
        packet = native(*args, **kwargs)
        r = packet["retrieval"]
        require(not r["omitted"] and [x["id"] for x in r["ranked"]] == r["provided_complete_ids"],
                "The selected material exceeds the context")
        return packet
    with (patch.object(run.step.base.p, "REFERENCE_TOKEN_CAP", 131072),
          patch.object(run.step.base.p, "reference_packet", make)):
        yield


@contextmanager
def previous_bm25f(task, out):
    archive = h.BASE / "bm25f_50" / (task + "_checks")
    if task == "step":
        transport = run.step.base.runtime.transport
        real = transport.chat_response
        native_check = bm.fmt.step.check_published
        prior_cache = archive/"judge_cache/judgments"
        for saved in sorted(prior_cache.glob("*/result.json")):
            key = saved.parent.name
            official = h.BASE/"step_judge_lines/judgments"/key
            cached = out/"judge_cache/judgments"/key
            if not cached.exists():
                h.paired.link_frozen(cached, official if (official/"result.json").exists() else saved.parent)

        def check(root,row,phase,arm,memory,plan,tok,client):
            try:
                return native_check(root,row,phase,arm,memory,plan,tok,client)
            except ValueError:
                path = run.step.base.path_for(root,phase,arm,row)
                if not path.exists() or phase!="formal":
                    raise
                return queue.retain_failed_check(path,plan)
        def send(client, **kwargs):
            rel = Path(kwargs["request_path"]).relative_to(out)
            if rel.parts[:1] != ("formal",):
                return real(client, **kwargs)
            with (patch.object(transport, "chat_response", real), patch.object(h.replay, "ARM", rel.parts[1]),
                  h.replay.recorded_transport(out, archive, strict=False)):
                return transport.chat_response(client, **kwargs)
        with patch.object(transport, "chat_response", send), patch.object(bm.fmt.step,"check_published",check):
            yield
    else:
        native = run.final.request_once
        def one(root, dest, msgs, limit, validator, plan, tok, client, **kwargs):
            old = archive / dest.relative_to(out)
            if (old / "result.json").is_file():
                body = vr.read(old / "request.json")["request"]
                if (body["messages"], body["max_tokens"]) == (msgs, limit):
                    historical = vr.read(old / "result.json")
                    cfg = dict(configuration=plan["configuration"], configuration_sha256=historical["configuration_sha256"])
                    h.paired.link_frozen(dest, old)
                    return run.final.saved_request(old, msgs, limit, validator, cfg, available=kwargs["available"])
            return native(root, dest, msgs, limit, validator, plan, tok, client, **kwargs)
        with patch.object(run.final, "request_once", one):
            yield


def wait_for_release(task, root, progress):
    def ready():
        return all((aligned(task, arm) / "alignment_result.json").is_file() for arm in run.ARMS)
    queue.wait_for(ready, root / "STOP", progress, "waiting_for_" + task + "_groups")


def bm25f(folder, gpu, progress):
    original = bm.replay.OUT / "cohort.json"
    ids = vr.read(original)
    new = ROOT / "bm25f"
    save(new / "cohort.json", ids)
    for task in ("step", "final"):
        wait_for_release(task, new, progress)
        src = view(task)
        selected = ids[src.name]
        require(len(set(selected)) == len(selected) == 50, "BM25F cohort changed")
        rows = {r["id"]: r for r in vr.read(src / "inputs.json")}
        cohort = [(src, [rows[sid] for sid in selected])]
        # The historical replay runs both cohorts in one invocation. Keep its
        # packets and search algorithm, and attest only the completed cohort.
        def receipt(path, value):
            if path == new / "cohort.json":
                require(value == {src.name: selected}, "Native BM25F cohort changed")
            elif path == new / "cpu_complete.json":
                require(value == dict(pairs=300, script_sha256=vr.sha(Path(bm.replay.__file__))),
                        "Unexpected historical receipt")
                for sid in selected:
                    for arm in run.ARMS:
                        require((new / src.name / sid / arm / "receipt.json").is_file(), "Missing native packet")
                save(new / ("cpu_" + task + ".json"), dict(value, pairs=150))
            else:
                save(path, value)
        bank = src if task == "final" else run.materials.OUT
        with (complete_packets(), patch.multiple(bm.replay, BASE=src.parent, OUT=new, inputs=lambda:cohort),
              patch.object(bm.st, "OUT", bank), patch.object(run.final, "immutable", receipt)):
            bm.replay.run()
            out = new / (task + "_checks")
            out.mkdir(parents=True, exist_ok=True)
            stamp = vr.digest([vr.sha(original), vr.sha(src / "plan.json"), vr.sha(new / ("cpu_" + task + ".json")),
                               vr.sha(Path(__file__)), task])
            if not (out / "complete.json").exists():
                def idle():
                    snap = h.node.host.resources()
                    return h.node.host.idle_card(dict(snap, gpus=[g for g in snap["gpus"] if int(g[0]) == gpu]))
                queue.wait_for(idle, new / "STOP", progress, "waiting_for_idle_gpu_" + task)
                with previous_bm25f(task, out):
                    bm.run(task, gpu, out, stamp)
            require(vr.read(out / "complete.json") == dict(questions=50, configuration_sha256=stamp),
                    "BM25F completion mismatch")
            for sid in ids[src.name]:
                for arm in run.ARMS:
                    ref = new / src.name / sid / arm
                    receipt = vr.read(ref / "receipt.json")
                    if not receipt.get("changed"):
                        continue
                    if task == "step":
                        dest = run.step.base.path_for(out, "formal", arm, {"id": sid}).parent / "turn_02"
                    else:
                        dest = out / "checks" / sid / arm / "check"
                    pkt = vr.read(ref / "packet.json")
                    raw = vr.read(dest / ("response.sse" if task == "step" else "raw.json"))
                    req = vr.read(dest / "request.json")["request"]
                    require(req["messages"] == pkt["messages"] and len(raw["prompt_token_ids"]) ==
                            raw["usage"]["prompt_tokens"] <= 131072 - req["max_tokens"], "BM25F delivery drift")
    save(new / "release.json", dict(original_cohort=vr.sha(original),
             step=vr.sha(new / "step_checks/complete.json"), final=vr.sha(new / "final_checks/metrics.json")))


def dual(_folder, _gpu, progress):
    wait_for_release("step", ROOT / "two_readers", progress)
    original = readers.ROOT
    report = vr.read(original / "shared_readout.json")
    pub_file = original / "shared_publication.json"
    require(vr.sha(pub_file) == report["publication"] and vr.sha(original / "shared_protocol.json") == report["protocol"],
            "Original two-reader definition changed")
    old = vr.read(pub_file)
    old_full = vr.read(original / "final_publication.json")["full"]
    base_rows, records = readers.audit.old.originals()
    archive, _ = readers.audit.legacy()
    _, old_decisions = archive.amended_decisions(h.OLD_STEP, base_rows)
    decisions = {}
    for meta in readers.replay.FRESH.glob("gpu*/blind/records/*.json"):
        receipt = vr.read(meta)
        where, sid = Path(receipt["path"]), receipt["detail"]["id"]
        require(vr.sha(where) == receipt["sha256"], "Changed second reader")
        for d in vr.read(where)["diagnostics"]:
            msg = merge.judge.lines.messages(base_rows[sid], d)
            key = vr.digest([sid, msg])
            orig = meta.parents[1] / "judgments" / key
            v = vr.read(orig / "result.json")
            require(vr.read(orig / "request.json")["request"]["messages"] == msg, "Changed reader judgment")
            val = v["value"] or readers.p.policy.release.revise_empty_root(base_rows[sid], v, orig)
            if val is None:
                require(v["status"] == "content_failure", "Missing original judge")
                val = dict(location_status="content_failure", span=None, effective_decision=dict(
                    disposition="unclear", root_ids=[], source_quote="", rationale="Unusable first round."))
            decisions[sid, key] = val
    bindings = vr.read(h.OLD_STEP / "step_judge_first_pass/publication.json")["bindings"]
    for item in bindings:
        for key in item["keys"]:
            loc = (item["id"], key)
            if item["arm"] == "pure":
                decisions[loc] = old_decisions[key]
            else:
                decisions.setdefault(loc, old_decisions[key])
    # The historical seed samples row positions in the order in which the two
    # registered stages were assembled, before JSON serialization sorted IDs.
    step_groups = {}
    for stage in merge.EXTERNAL:
        directory = merge.OUT / stage
        published = "publication.json" if (directory / "results.json").exists() else "second_reader.json"
        source = vr.read(directory / ("results.json" if published == "publication.json" else "second_reader_replay.json"))
        require(vr.sha(directory / published) == source["publication"], "Changed protected reader order")
        for sid in vr.read(directory / published):
            require(sid not in step_groups and sid in old["step"], "Different original reader population")
            step_groups[sid] = {k:old["step"][sid][k] for k in ("pure","two_blind")}
    require(step_groups.keys() == old["step"].keys(), "Incomplete registered reader stages")
    for arm in run.ARMS:
        root = aligned("step", arm)
        publication, vals = archive.amended_decisions(root, base_rows)
        for item in publication["bindings"]:
            for key in item["keys"]:
                decisions.setdefault((item["id"], key), vals[key])
        for sid, result in step_groups.items():
            where = run.step.base.path_for(root, "formal", arm, {"id":sid})
            result[arm] = result["two_blind"] or readers.replay.distinct(
                [], vr.read(where)["diagnostics"], base_rows[sid]["prediction"])
    rep = vr.read(original / "shared_replication_publication.json")["step"]
    require(len(step_groups) == 99 and len(rep) == 51 and set(rep) <= step_groups.keys(), "Step cohort drift")
    groups = {"full":step_groups, "replication":{k:v for k,v in step_groups.items() if k in rep}}
    step_scores = {k:readers.replay.step_scores(g, decisions, base_rows, records, False)[0] for k,g in groups.items()}
    before = vr.read(original / "shared_step_scores.json")["scores"]
    require(all(step_scores[n][a] == before[n][a] for n in groups for a in ("pure", "two_blind")),
            "Previously frozen reader score changed")
    dest = ROOT / "two_readers"
    save(dest / "step_scores.json", dict(scores=step_scores, original=report["publication"],
         underlying=[vr.sha(aligned("step", a) / "alignment_result.json") for a in run.ARMS]))
    wait_for_release("final", dest, progress)
    final_scores, output = {}, {}
    for cohort, rows in (("english_64",old["final"]), ("bilingual_467",old_full)):
        published = {}
        for sid, source in rows.items():
            common = source["two_blind"]
            r = dict(pure=source["pure"], two_blind=common)
            for arm in run.ARMS:
                where = aligned("final", arm) / "formal" / arm / vr.digest(sid)[:24] / "result.json"
                r[arm] = readers.replay.overlay(common, readers.p.policy.verdict(vr.read(where)))
            published[sid] = r
        require(len(published) == (64 if cohort == "english_64" else 467), "Final population drift")
        final_scores[cohort] = readers.replay.final_scores(sorted(published), published, vr.read(h.OLD_FINAL / "labels_private.json"), False)
        original_scores = report["english_final_64" if cohort == "english_64" else "bilingual_second_reader_final_467"]
        require(all(final_scores[cohort][a] == original_scores[a] for a in ("pure", "two_blind")),
                "Original final readers changed")
        output[cohort] = published
    save(dest / "publication.json", dict(step=step_groups, final=output))
    save(dest / "release.json", dict(step=step_scores, final=final_scores, publication=vr.sha(dest / "publication.json"),
            original=report["publication"], issue_new_requests=0, underlying=[vr.sha(aligned(t, a) / "alignment_result.json")
            for t in ("step", "final") for a in run.ARMS]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("bm25f", "two_readers"))
    p.add_argument("--gpu", type=int, default=7)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    root = ROOT / args.method
    sig = vr.digest([args.method, args.gpu, vr.sha(Path(__file__)), vr.sha(run.materials.OUT / "family.json")])
    def action(folder):
        (bm25f if args.method == "bm25f" else dual)(folder, args.gpu, root / "progress.json")
    h.runtime.detached(root, args.attempt, sig, action, args.confirm)
