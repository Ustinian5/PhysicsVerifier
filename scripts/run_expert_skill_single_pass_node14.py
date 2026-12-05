"""Host the frozen single-pass comparison on one available node14 card."""
import argparse

import httpx

from scripts import expert_skill_single_pass as trial
from scripts import serve_frozen_bm25 as node
from scripts.timed_retrieval_runtime import detached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'confirm'))
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    node.node()
    results = node.host.HOT / 'results/qwen30b_step_verifier'
    out, _, _ = trial.prepare(results)
    signature = trial.sha(out / 'freeze.json')

    def run(folder):
        if (out / 'readout.json').is_file():
            return
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(node.host.HOT / 'models/gpt-oss-120b', local_files_only=True)
        snapshot = node.host.resources()
        eligible = [g for g in snapshot['gpus'] if int(g[0]) in (4, 5, 6, 7)]
        card = node.host.idle_card(dict(snapshot, gpus=eligible))
        node.require(card, 'No available node14 card')
        with node.service(folder, int(card[0]), out / 'STOP', signature) as url:
            with httpx.Client(trust_env=False) as client:
                trial.measure(results, endpoint=url, tokenizer=tokenizer, client=client)

    detached(out, args.attempt, signature, run, args.action == 'confirm')


if __name__ == '__main__':
    main()
