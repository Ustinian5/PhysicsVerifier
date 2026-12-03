"""Dispatch the completed API cohort to one idle authorized GPU, preferring node14."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace
from unittest.mock import patch

from cryptography.fernet import Fernet
from scripts import run_expert_rag_on_node13 as bridge

host, read, require = bridge.host, bridge.read, bridge.require
freeze, sha = host.final.immutable, host.vr.sha
NAME = "single_pass_cohort_20261203"
AREA13 = bridge.NODE13.with_name(NAME)
OUT = bridge.NODE14.with_name("single_pass_expert_rag") / "complete_cohort"
AREA14 = OUT / "node13_handoff"
INBOX = bridge.REQUESTS.with_name(NAME)
OUTBOX = bridge.RESPONSES.with_name(NAME)
WORK = AREA13 / "attempt-1"
PREVIOUS = bridge.NODE13.with_name("question_retrieval_relevance")
SERVICE_FILES = ("rule_framework/final_output_format.py", "rule_framework/rank_output.py",
                 "rule_framework/vllm_final_reasoning.py", "scripts/run_expert_rag_on_node13.py",
                 "scripts/run_node14_final_pilot.py", "scripts/serve_fixed_date_vllm.py",
                 "scripts/start_oss120b_step_service.sh")
IS_WORKER = socket.gethostname().split(".")[0] == "node13"


def setup():
    if IS_WORKER:
        manifest = read(AREA13 / "manifest.json")
        previous = read(PREVIOUS / "manifest.json")
        with patch.object(bridge, "PORT", previous["port"]):
            checkpoint = bridge.validate_worker(PREVIOUS, previous)
        require(checkpoint and manifest["weights"] == previous["weights"]
                and manifest["files"] == previous["files"] and manifest["versions"] == previous["versions"]
                and manifest["scheduler"] == sha(Path(__file__)), "Worker or checkpoint mismatch")
        for name in ("weights_verified.json", "checkpoint_cache.json"):
            prior = read(PREVIOUS / name)
            require(prior["manifest"] == sha(PREVIOUS / "manifest.json"), "Unbound checkpoint evidence")
            freeze(AREA13 / name, dict(prior, manifest=sha(AREA13 / "manifest.json"), prior_receipt=sha(PREVIOUS / name)))
        bridge.validate_worker(AREA13, manifest)
        OUTBOX.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(mode=0o700, exist_ok=True)
    else:
        from scripts import finish_single_pass_trial as finish
        prior = read(bridge.NODE14.with_name("expert_rag_paired") / "node13_handoff/manifest.json")
        plan = read(OUT / "plan.json")
        public = read(OUT / "public.json")
        messages = finish.trial.messages(public[plan["order"][0]])
        judge_archive = finish.ORIGINAL / "blind_judge/judgments"
        judge = read(next(p / "request.json" for p in judge_archive.iterdir() if (p / "request.json").is_file()))
        systems = sorted({hashlib.sha256(s.encode()).hexdigest() for s in
                         (messages[0]["content"], judge["request"]["messages"][0]["content"])})
        AREA14.mkdir(mode=0o700, exist_ok=True)
        freeze(AREA14 / "manifest.json", dict(prior, design=sha(OUT / "plan.json"), systems=systems,
               files={n:sha(host.ROOT / n) for n in SERVICE_FILES},
               port=bridge.PORT, scheduler=sha(Path(__file__))))
        key = AREA14 / "transport.key"
        if not key.exists():
            with key.open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(Fernet.generate_key())
        INBOX.mkdir(parents=True, exist_ok=True)


def worker(exchange):
    with host.final.base.r.run_lock(AREA13 / "handoff.lock"), patch.multiple(host, HOT=AREA13.parents[1], PORT=bridge.PORT):
        host.final.base.runtime.wait_detached(WORK, exchange.design)
        try:
            while not exchange.terminal(INBOX).exists():
                if next(INBOX.glob("request-*.bin"), None):
                    bridge.worker(exchange, WORK)
                    if (WORK / "release.json").exists():
                        bridge.export_release(exchange, WORK)
                    break
                idle = host.idle_card(host.resources()) if not host.sockets(["-Hltn"]) else None
                host.vr.atomic(OUTBOX / "availability.json", dict(design=exchange.design, unix=time.time(),
                                idle=bool(idle), confirmed=read(WORK / "disconnect_acceptance.json")["passed"]))
                time.sleep(6)
            exchange.put(exchange.terminal(OUTBOX), dict(state="complete"))
        except BaseException as exc:
            exchange.put(exchange.terminal(OUTBOX), dict(state="failed", reason=str(exc)))
            raise


def first_request(finish, ctx):
    trial = finish.trial
    plan = read(OUT / "plan.json")
    public, pairs, banks = [read(OUT / (s + ".json")) for s in ("public","pairs","banks")]
    cfg = read(trial.PURE / "plan.json")["configuration"]
    for sid in plan["order"]:
        for arm in sorted(trial.ARMS[1:], key=lambda a:trial.digest([sid,a])):
            if not (OUT / "checks" / arm / sid / "result.json").is_file():
                _, body = trial.baseline(public[sid], cfg, ctx.tokenizer)
                return dict(body, messages=trial.messages(public[sid], banks[pairs[sid]["source"]][arm]))
    raise RuntimeError("All checks already exist; use offline verification or the pending judge stage")


def coordinate(exchange):
    from scripts import finish_single_pass_trial as finish
    trial = finish.trial
    trial.study.t.node.node()
    native = trial.study.merge.trial.runtime
    @contextmanager
    def dispatch(folder, cards, port):
        require(folder == OUT and port == bridge.PORT and exchange.design == sha(OUT / "plan.json"), "Wrong cohort")
        using_worker = False
        with native(folder, cards, port) as (ctx, native_start):
            def start():
                nonlocal using_worker
                while True:
                    require(not (OUT / "STOP").exists(), "Stop requested")
                    snap = host.resources()
                    idle14 = any(host.idle_card(dict(snap, gpus=[r for r in snap["gpus"] if int(r[0]) == g])) for g in cards)
                    if idle14 and not host.sockets(["-Hltn"]):
                        host.vr.atomic(AREA14 / "selection.json", dict(host="node14", unix=time.time(), design=exchange.design))
                        exchange.put(exchange.terminal(INBOX), dict(state="input_closed"))
                        native_start()
                        return
                    path = OUTBOX / "availability.json"
                    status = read(path) if path.exists() else {}
                    if (status.get("design") == exchange.design and status.get("confirmed") and status.get("idle")
                            and time.time() - status["unix"] < 25 and not exchange.terminal(OUTBOX).exists()):
                        break
                    host.vr.atomic(OUT / "progress.json", dict(state="waiting_for_idle_gpu", primary="node14",
                                   fallback="node13", fallback_heartbeat=status.get("unix"), unix=time.time()))
                    time.sleep(6)
                using_worker = True
                host.vr.atomic(AREA14 / "selection.json", dict(host="node13", unix=time.time(), design=exchange.design))
                body = first_request(finish, ctx)
                exchange.put(INBOX / ("request-" + bridge.signed(body) + ".bin"), body)
                while not (OUTBOX / "ready-1.bin").exists():
                    require(not exchange.terminal(OUTBOX).exists() and not (OUT / "STOP").exists(), "Worker failed before readiness")
                    time.sleep(2)
                ctx.client, ctx.url = exchange, bridge.BASE + "/v1"
                host.vr.atomic(OUT / "progress.json", dict(state="inference", host="node13", unix=time.time()))
            try:
                yield ctx, start
            finally:
                exchange.put(exchange.terminal(INBOX), dict(state="input_closed"))
                if using_worker:
                    deadline = time.monotonic() + 180
                    while not exchange.terminal(OUTBOX).is_file() and time.monotonic() < deadline:
                        time.sleep(2)
                    require(exchange.terminal(OUTBOX).is_file() and exchange.get(exchange.terminal(OUTBOX))["state"] == "complete",
                            "Unverified worker exit; inspect its original state")
    with patch.multiple(trial, OUT=OUT, CODE=finish.CODE), finish.reuse_existing_judges(), \
            patch.object(trial.study.merge.trial, "runtime", dispatch), patch.object(host, "PORT", bridge.PORT):
        trial.run(False)


def verify(exchange):
    from scripts import finish_single_pass_trial as finish
    from transformers import AutoTokenizer
    trial = finish.trial
    trial.study.t.node.node()
    selected = read(AREA14 / "selection.json")["host"]
    with patch.multiple(trial, OUT=OUT, CODE=finish.CODE), finish.reuse_existing_judges():
        if selected == "node14":
            trial.run(True)
        else:
            release = exchange.get(OUTBOX / "node13-release-1.bin")
            require(release["accepted"] and release["gauges"] and not any(release["gauges"].values())
                    and not any(release[k] for k in ("owned_gpu_pids","session_workers","port_listeners")),
                    "Worker GPU release failed")
            plan = trial.verify()
            tokenizer = AutoTokenizer.from_pretrained(host.HOT / "models/gpt-oss-120b", local_files_only=True)
            ctx = SimpleNamespace(client=None, tokenizer=tokenizer)
            trial.generate(plan, ctx)
            trial.score(plan, ctx)
            raw = {}
            for folder in list((OUT / "checks").glob("*/*")) + list((OUT / "blind_judge/judgments").iterdir()):
                if not folder.is_symlink():
                    req = read(folder / "request.json")["request"]
                    raw[bridge.signed(req)] = trial.digest(read(folder / "raw.json"))
            verified = {}
            for p in INBOX.glob("request-*.bin"):
                req = exchange.get(p)
                key = bridge.signed(req)
                reply = exchange.get(OUTBOX / ("response-" + key + ".bin"))
                require(p.name == "request-" + key + ".bin" and reply["status"] == 200, "Request or HTTP mismatch")
                verified[key] = trial.digest(json.loads(reply["text"]))
            require(verified == raw, "Cross-node responses differ from the scoring evidence")
            freeze(OUT / "verification.json", dict(node=selected, design=exchange.design, release=release,
                   readout=sha(OUT / "readout.json"), offline_replay=True, matched_remote_responses=len(verified)))
        finish.evidence()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("setup","run","confirm","verify"))
    args = cli.parse_args()
    require(socket.gethostname().split(".")[0] in ("node13","node14"), "Use an authorized node")
    if args.action == "setup":
        setup()
        return
    area = AREA13 if IS_WORKER else AREA14
    exchange = bridge.Exchange(area, 1)
    require(exchange.manifest["scheduler"] == sha(Path(__file__)), "Scheduler changed after setup")
    with patch.multiple(bridge, REQUESTS=INBOX, RESPONSES=OUTBOX, NODE13=AREA13, NODE14=OUT):
        if args.action == "confirm":
            host.final.confirm(WORK if IS_WORKER else OUT, exchange.design)
        elif args.action == "verify":
            require(not IS_WORKER, "Verify on the evidence node")
            verify(exchange)
        elif IS_WORKER:
            worker(exchange)
        else:
            coordinate(exchange)


if __name__ == "__main__":
    main()
