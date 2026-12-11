"""Finish the official-answer 120B tree in an isolated directory on node14."""
import argparse
import shutil
import threading

from scripts import run_corrected_pipeline as pipeline
from scripts import serve_frozen_bm25 as node
from scripts import timed_retrieval_runtime as runtime

vr, require = pipeline.vr, pipeline.require
ROOT = node.host.HOT / 'results/qwen30b_step_verifier/english_blind_verifier/full_reference_units'
SOURCE = ROOT / 'libraries'
OUT = ROOT / 'tree_release_20261211'
PLAN = '5b604d5c579bdc170c88573e3d146db764f93da8316f1ad8fe8ffe6256e27dad'
CHECKPOINT = 'cd14a179a28191992a1dc5d983e44afc5096d91f8a2f65ea1d79cd8b94688d82'


def prepare():
    plan = vr.read(SOURCE / 'plan.json')
    cfg = plan['configuration']
    require(vr.digest(cfg) == plan['configuration_sha256'] == PLAN, 'Wrong construction plan')
    require(all(vr.sha(node.host.ROOT / n) == h for n, h in cfg['code'].items()), 'Construction code changed')
    require(all(vr.sha(SOURCE / n) == h for n, h in cfg['frozen_files'].items()), 'Construction data changed')
    delivery = ROOT / 'construction/reference_delivery.json'
    accepted = vr.read(SOURCE / 'rag_source_acceptance.json')
    require(accepted['passed'] and accepted['library_plan_sha256'] == vr.sha(SOURCE / 'plan.json') and vr.sha(delivery) == accepted['delivery_sha256'] and
            vr.read(delivery)['profile'] == cfg['reference_profile'] == pipeline.extraction.REFERENCE_PROFILE and
            vr.read(delivery)['reviewed'] == accepted['source_questions'] == 1952, 'Reference delivery mismatch')
    checkpoint = SOURCE / 'tree_progress.json'
    require(vr.sha(checkpoint) == vr.read(ROOT / 'checkpoint_stop.json')['tree']['progress_sha256']
            == CHECKPOINT, 'Different starting checkpoint')
    for name in ['plan.json', *cfg['frozen_files']]:
        link = OUT / name
        if not link.exists():
            link.symlink_to(SOURCE / name)
        require(vr.sha(link) == vr.sha(SOURCE / name), 'Resume input differs')
    if not (OUT / 'tree_progress.json').exists():
        for parent in ('raw', 'decoded'):
            for stage in (SOURCE / parent).glob('tree_*'):
                shutil.copytree(stage, OUT / parent / stage.name, dirs_exist_ok=True)
        tmp = OUT / 'initial_progress.tmp'
        shutil.copyfile(checkpoint, tmp)
        tmp.replace(OUT / 'tree_progress.json')
    return cfg


def run(folder, gpu):
    cfg = prepare()
    bundle = vr.read(OUT / 'tree_bundle.json')
    allowed = {sid for row in vr.read(OUT / 'cases.json') for sid in row['source_ids']}
    require(len(bundle['rules']) == 1460 and all(set(row['sample_ids']) <= allowed for row in bundle['rules']),
            'Rule provenance differs from reference-visible reviews')
    state = vr.unseal(OUT / 'tree_progress.json')['state']
    if state['phase'] != 'done':
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(node.host.HOT / 'models/gpt-oss-120b', local_files_only=True)
        with node.service(folder, gpu, OUT / 'STOP', PLAN, fixed_date=cfg['transport']['fixed_date']) as url:
            require(url == cfg['transport']['auditor_api'], 'Unexpected private endpoint')
            pipeline.build_tree(OUT, cfg, tokenizer, threading.Event())
    else:
        pipeline.build_tree(OUT, cfg, None, threading.Event())
    report = vr.read(OUT / 'materials/tree_report.json')
    require(report['validation']['valid'] and report['counts']['all_candidates_preserved'] and
            report['counts']['placed_rules'] > 0, 'Incomplete catalog')
    pipeline.immutable(OUT / 'tree_build_complete.json', dict(configuration_sha256=PLAN,
        reference_profile=cfg['reference_profile'], checkpoint_sha256=CHECKPOINT, counts=report['counts'],
        files={n: vr.sha(OUT / n) for n in ('materials/catalog.json', 'materials/tree_report.json', 'tree_progress.json')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', type=int)
    parser.add_argument('--gpu', type=int, default=7)
    parser.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    runtime.detached(OUT, args.attempt, PLAN, lambda folder: run(folder, args.gpu), args.confirm)
