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
    parser.add_argument('--study', choices=('development', 'dev-sections', 'dev-quoted', 'dev-claims', 'dev-enriched', 'replica-claims', 'replica-enriched', 'dev-worked', 'replica-worked', 'dev-counterexample', 'replica-counterexample', 'pooled-causes', 'continuation', 'validation-ledger', 'validation-inline'))
    parser.add_argument('--wait-for-card', action='store_true', help='Wait without opening a GPU service until an authorized card is idle')
    args = parser.parse_args()
    node.node()
    results = node.host.HOT / 'results/qwen30b_step_verifier'
    if args.study:
        from scripts import expert_skill_transfer_study as study
        if args.study.startswith('validation-') and args.study != 'validation-' + study.choose(results):
            raise ValueError('Validation is reserved for the prespecified development winner')
        suites = {'development':('dev-ledger','dev-inline'), 'continuation':('replica-claims','dev-enriched')}
        names = suites.get(args.study,(args.study,))
        if args.study != 'continuation':
            for name in names:
                study.require_replication_gate(results, name)
        batches = [study.prepare(results, name) for name in names]
        out = batches[0][0].parent / args.study if len(names)>1 else batches[0][0]
        if len(names)>1:
            trial.transport.immutable(out/'freeze.json', {name:trial.sha(batch[0]/'freeze.json')
                                                        for name,batch in zip(names,batches)})
    else:
        batches = [None]
        out, _, _ = trial.prepare(results)
    signature = trial.sha(out / 'freeze.json')

    def run(folder):
        selected = batches
        if args.study == 'continuation':
            prior = out.parent/'dev-claims'
            while not ((prior/'readout.json').is_file() and any(
                    (p.parent/'release.json').is_file() and trial.read(p)['code']==0
                    for p in (prior/'attempts').glob('*/exit.json'))):
                node.require(not (out/'STOP').exists(), 'STOP requested')
                time.sleep(30)
            passed = study.passes_gate(results,'dev-claims')
            trial.transport.immutable(out/'selection.json',dict(prior=trial.sha(prior/'readout.json'),
                    next='replica-claims' if passed else 'dev-enriched'))
            selected = batches if passed else batches[1:]
        pending = [batch for batch in selected if not ((batch[0] if batch else out)/'readout.json').is_file()]
        if args.study=='continuation' and (out.parent/'replica-claims/readout.json').exists() and study.passes_gate(results,'replica-claims'):
            return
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
                    name = prepared[0].name if prepared else None
                    validator_for = None
                    if name=='pooled-causes':
                        validator_for = study.cause_validator
                    if name in ('dev-sections','dev-quoted'):
                        validator_for = study.section_validator if name=='dev-sections' else study.quoted_validator
                    source = study.reuse_source(prepared[0].parent,name) if name else None
                    trial.measure(results, endpoint=url, tokenizer=tokenizer, client=client, prepared=prepared,
                                  validator_for=validator_for, reuse=source)
                    if name and name.endswith(('-enriched','-worked','-counterexample')):
                        study.record_original_targets(results,name)
                    if args.study=='continuation' and name=='replica-claims' and study.passes_gate(results,name):
                        break

    detached(out, args.attempt, signature, run, args.action == 'confirm')


if __name__ == '__main__':
    main()
