"""Host the frozen single-pass comparison on one available node14 card."""
import argparse
import time

import httpx

from scripts import expert_skill_single_pass as trial
from scripts import serve_frozen_bm25 as node
from scripts.timed_retrieval_runtime import detached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'confirm'))
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--study', choices=('development', 'dev-sections', 'dev-quoted', 'dev-claims', 'validation-ledger', 'validation-inline'))
    parser.add_argument('--wait-for-card', action='store_true', help='Wait without opening a GPU service until an authorized card is idle')
    args = parser.parse_args()
    node.node()
    results = node.host.HOT / 'results/qwen30b_step_verifier'
    if args.study:
        from scripts import expert_skill_transfer_study as study
        if args.study.startswith('validation-') and args.study != 'validation-' + study.choose(results):
            raise ValueError('Validation is reserved for the prespecified development winner')
        names = ('dev-ledger', 'dev-inline') if args.study == 'development' else (args.study,)
        batches = [study.prepare(results, name) for name in names]
        out = batches[0][0].parent / 'development' if len(names)>1 else batches[0][0]
        if len(names)>1:
            trial.transport.immutable(out/'freeze.json', {name:trial.sha(batch[0]/'freeze.json')
                                                        for name,batch in zip(names,batches)})
    else:
        batches = [None]
        out, _, _ = trial.prepare(results)
    signature = trial.sha(out / 'freeze.json')

    def run(folder):
        pending = [batch for batch in batches if not ((batch[0] if batch else out)/'readout.json').is_file()]
        if not pending:
            return
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(node.host.HOT / 'models/gpt-oss-120b', local_files_only=True)
        while True:
            node.require(not (out / 'STOP').exists(), 'STOP requested')
            snapshot = node.host.resources()
            eligible = [g for g in snapshot['gpus'] if int(g[0]) in (4, 5, 6, 7)]
            card = node.host.idle_card(dict(snapshot, gpus=eligible))
            if card:
                break
            node.require(args.wait_for_card, 'No available node14 card')
            time.sleep(60)
        with node.service(folder, int(card[0]), out / 'STOP', signature) as url:
            with httpx.Client(trust_env=False) as client:
                for prepared in pending:
                    validator_for = None
                    if args.study in ('dev-sections','dev-quoted'):
                        validator_for = study.section_validator if args.study=='dev-sections' else study.quoted_validator
                    trial.measure(results, endpoint=url, tokenizer=tokenizer, client=client, prepared=prepared,
                                  validator_for=validator_for)

    detached(out, args.attempt, signature, run, args.action == 'confirm')


if __name__ == '__main__':
    main()
