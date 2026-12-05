"""Run a complete frozen skill batch on node13 after the node14 queue is relinquished."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shlex
import socket
import sys
import time

import httpx

from scripts import expert_skill_transfer_study as study
from scripts import serve_frozen_bm25 as server
from scripts.timed_retrieval_runtime import detached

base, host = study.base, server.host
HOT = Path('/data2/visitor/huhengyuan')
RUNS = HOT / 'physicsverifier_results'
PROOF = RUNS / 'expert_rag_paired'
ENV = Path('/home/visitor/huhengyuan/envs/physicsverifier')
PORT = 18253
STAGES = ('dev-claims', 'replica-claims', 'dev-enriched', 'replica-enriched')


def check_host():
    host.require(socket.gethostname().split('.')[0] == 'node13' and Path(sys.prefix) == ENV,
                 'Use the personal node13 environment')
    host.HOT, host.PORT = HOT, PORT
    os.environ['TIKTOKEN_ENCODINGS_BASE'] = '/home/visitor/huhengyuan/.cache/gptoss120b/harmony'


def launcher():
    manifest = base.read(PROOF / 'manifest.json')
    cache_path = PROOF / 'checkpoint_cache.json'
    receipt = base.sha(cache_path)
    host.require(receipt == '03ab215107b5fe8051290db48c60f7006e7349d34ba1064a57110a737d187c03',
                 'Cached checkpoint verification changed')
    cache = base.read(cache_path)
    protocol = base.read(base.DESIGN / 'protocol.json')
    model = protocol['model']
    host.require(cache['manifest'] == base.sha(PROOF / 'manifest.json') and cache['weights'] == manifest['weights']
                 and cache['model'] == manifest['model'] == model and manifest['date'] == protocol['fixed_harmony_date']
                 and manifest['port'] == PORT, 'Checkpoint or service identity changed')
    host.require(all(importlib.metadata.version(k) == v for k, v in manifest['versions'].items()),
                 'Inference runtime changed')
    physical = Path(cache['directory'])
    sizes = cache['auditor_weight_stat_snapshot']
    host.require(set(sizes) == set(manifest['weights']) == {p.name for p in physical.iterdir()},
                 'Checkpoint inventory changed')
    for name, entry in sizes.items():
        st = (physical / name).stat()
        host.require((st.st_size, st.st_mtime_ns) == (entry['bytes'], entry['mtime_ns']), 'Checkpoint changed: '+name)
    project = base.cohort.PROJECT
    for name in (host.LAUNCHER, 'scripts/serve_fixed_date_vllm.py'):
        host.require(base.sha(project / name) == manifest['files'][name], 'Frozen launcher changed: '+name)
    script = (project / host.LAUNCHER).read_text()
    substitutions = {
        f'root=Path({model!r})': f'root=Path({str(physical)!r})',
        "probe=Path('/slow_share2/huhengyuan/physicsverifier_results/qwen30b_corpus/service/runtime_probe_auditor/manifest.json')":
            f'probe=Path({str(cache_path)!r})',
        '--model '+model+' --served-model-name': '--model '+shlex.quote(str(physical))+' --served-model-name',
    }
    for old, new in substitutions.items():
        host.require(script.count(old) == 1, 'Unexpected frozen launcher')
        script = script.replace(old, new)
    host.require(script.count('18083') == 2, 'Unexpected loopback port')
    return physical, script.replace('18083', str(PORT)), protocol, receipt


def next_stage(root, passes):
    for version in ('claims', 'enriched'):
        for phase in ('dev', 'replica'):
            name = f'{phase}-{version}'
            if not (root/name/'readout.json').is_file():
                return name
            if not passes(name):
                break
        else:
            return None
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'run', 'confirm'))
    parser.add_argument('--study', default='dev-claims', choices=(*STAGES, 'continuation-node13'))
    parser.add_argument('--attempt', default=1, type=int)
    args = parser.parse_args()
    check_host()
    results = RUNS / 'skill_transfer_inputs'
    follow = args.study == 'continuation-node13'
    batches = {name:study.prepare(results,name) for name in (STAGES if follow else (args.study,))}
    root = next(iter(batches.values()))[0].parent
    out = root/args.study
    if follow:
        base.transport.immutable(out/'freeze.json', {name:base.sha(batch[0]/'freeze.json')
                                                    for name,batch in batches.items()})
    signature = base.sha(out / 'freeze.json')
    if args.action == 'verify':
        launcher()
        print(signature)
        return
    if not follow:
        study.require_replication_gate(results, args.study)

    def pending():
        if follow:
            return next_stage(root, lambda name: study.passes_gate(results,name))
        return None if (out/'readout.json').is_file() else args.study

    def run(folder):
        if follow:
            prior = root/'dev-claims'
            while not ((prior/'readout.json').is_file() and any(
                    (p.parent/'release.json').is_file() and base.read(p)['code']==0
                    for p in (prior/'attempts').glob('*/exit.json'))):
                host.require(not (out/'STOP').exists(), 'STOP requested')
                time.sleep(20)
        name = pending()
        if name is None:
            return
        physical, script, protocol, proof = launcher()
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(physical, local_files_only=True)
        card = host.idle_card(host.resources())
        while card is None:
            host.require(follow and not (out/'STOP').exists(), 'STOP requested or no idle node13 card')
            time.sleep(60)
            card = host.idle_card(host.resources())
        with server.serve_verified_card(folder, int(card[0]), out/'STOP', signature,
                model=protocol['model'], date=protocol['fixed_harmony_date'], script=script,
                project=base.cohort.PROJECT, locks=RUNS, cache=HOT/'physicsverifier_cache/oss120b_corrected',
                extra_env={}, proof=proof) as endpoint:
            with httpx.Client(trust_env=False) as client:
                while name is not None:
                    study.require_replication_gate(results,name)
                    if follow:
                        base.transport.immutable(out/'decisions'/f'{name}.json',
                            {k:base.sha(root/k/'readout.json') for k in STAGES if (root/k/'readout.json').is_file()})
                    original = root/name.replace('enriched','claims')
                    reuse = original if name.endswith('-enriched') and (original/'readout.json').exists() else None
                    base.measure(results, endpoint=endpoint, tokenizer=tokenizer, client=client,
                                 prepared=batches[name], reuse=reuse)
                    study.record_original_targets(results,name)
                    name = pending()

    detached(out, args.attempt, signature, run, args.action == 'confirm', check_host=check_host)


if __name__ == '__main__':
    main()
