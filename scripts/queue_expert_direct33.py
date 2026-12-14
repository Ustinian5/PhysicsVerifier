"""Wait on CPU for a free node14 GPU before starting the frozen direct checks."""
import argparse
import time

import httpx

from scripts import expert_direct33 as study

server = study.runner.server


def wait_for_card(out, folder):
    while True:
        study.require(not (out / "STOP").exists(), "Queue stopped")
        if (folder / "withdraw").exists():
            study.write(folder / "withdrawn.json", dict(before_deployment=True))
            return None
        snapshot = server.host.resources()
        study.require(snapshot["disk_free_bytes"] > 10**10, "Insufficient space")
        snapshot["gpus"] = [g for g in snapshot["gpus"] if int(g[0]) in (4, 5, 6, 7)]
        card = server.host.idle_card(snapshot)
        if card and not server.host.sockets(["-Hltn"]):
            return int(card[0])
        study.atomic(folder / "queue.json", dict(state="waiting_for_free_card", unix=time.time()))
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "confirm"])
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    server.node()
    out = server.host.HOT / "results" / study.NAME
    study.verify(out)
    signature = study.sha(out / "freeze.json")

    def run(folder):
        from transformers import AutoTokenizer

        study.require(not (out / "readout.json").exists(), "Experiment already finished")
        tokenizer = AutoTokenizer.from_pretrained(server.host.HOT / "models/gpt-oss-120b", local_files_only=True)
        card = wait_for_card(out, folder)
        if card is None:
            return
        study.write(folder / "selected.json", dict(gpu=card, queue=study.sha(__file__)))
        with server.service(folder, card, out / "STOP", signature) as url:
            with httpx.Client(trust_env=False) as client:
                study.measure(out, url, tokenizer, client)
        study.require(study.measure(out, url) == study.read(out / "readout.json"), "Replay mismatch")
        study.write(folder / "replay.json", dict(result=study.sha(out / "readout.json"), freeze=signature))

    study.runner.detached(out, args.attempt, signature, run, args.action == "confirm", check_host=server.node)


if __name__ == "__main__":
    main()
