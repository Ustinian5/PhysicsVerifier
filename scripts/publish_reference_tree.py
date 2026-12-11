"""Replay the completed tree from saved 120B replies and publish a content-addressed catalog."""
import argparse
from pathlib import Path
import shutil
import tempfile
import time

from rule_framework.current_120b_tree import current_catalog
from scripts import release_reference_tree as build
from scripts.audit_verifier_library_scale import RecordedResponses

vr, require, pipeline = build.vr, build.require, build.pipeline


class Replay:
    def __init__(self):
        self.state = pipeline.tree.initial_state()

    def save(self):
        pass


def replay(out, cfg, bundle, completed):
    progress = Replay()
    english = pipeline.en.active(cfg)
    options = dict(english=english, optional_fields=pipeline.review_fields.compact(bundle))
    # Decode the original Harmony messages to retain the author's JSON key order
    # in assistant drafts serialized by the omission-repair prompt.
    raw_files = {}
    for path in (out / 'decoded').glob('tree_*/*.json'):
        ev = vr.read(path)['evidence']
        raw_files[ev['file']] = ev['sha256']
    journal = RecordedResponses(out, raw_files, cfg['transport'])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(build.node.host.HOT / 'models/gpt-oss-120b', local_files_only=True)
    with tempfile.TemporaryDirectory(dir=out, prefix='.replay-') as temp:
        scratch = Path(temp)

        def call(stage, key, payload):
            name = 'tree_' + stage
            messages = pipeline.tree.messages(stage, payload, **options)
            value, _ = pipeline.model_json(scratch, journal, tokenizer, name, key, messages)
            relative = Path('decoded') / name / (vr.digest(key) + '.json')
            require(vr.read(scratch / relative) == vr.read(out / relative), 'Original effective input or output changed')
            return value

        organizer = pipeline.tree.Organizer(bundle, progress, call, english=english)
        while progress.state['jobs_committed'] < completed['jobs_committed']:
            organizer.step()
    require(completed == progress.state and journal.seen == set(raw_files), 'Original requests do not reproduce the saved tree')
    return organizer, raw_files


def isolation(out, catalog):
    source = build.ROOT / 'construction'
    approved = vr.read(source / 'build_scope.json')
    hipho = Path(approved['hipho_audit'])
    rag_proof = vr.read(build.SOURCE / 'rag_isolation.json')
    require(vr.sha(hipho) == approved['evidence'][str(hipho)] == rag_proof['hipho_audit_sha256'] and
            vr.sha(out / 'heldout_questions.json') == rag_proof['heldout_questions_sha256'],
            'Held-out population changed')
    external = pipeline.isolation.Audit(vr.read(hipho)['question_references'])
    internal = pipeline.isolation.Audit(vr.read(out / 'heldout_questions.json'))
    registry = pipeline.TreeMemory(catalog)
    hits = []
    for store in (registry.memory, registry.nodes):
        for doc in store.docs.values():
            row = dict(id=doc['id'], question='', context='', answer='', prediction=doc['title'] + '\n' + doc['text'])
            own, other = internal.matches(row), external.matches(row)
            if own or other:
                hits.append(dict(id=doc['id'], internal=own, external=other))
    vr.atomic(out / 'tree_isolation.json', dict(matches=hits, internal_sha256=vr.sha(out / 'heldout_questions.json'),
                                               hipho_audit_sha256=vr.sha(hipho)))
    require(not hits, 'Review the derived-material overlap candidates before publishing')


def publish(out, folder):
    cfg = build.prepare()
    sources = vr.read(build.SOURCE / 'source_evidence.json')
    require(vr.digest(sources) == cfg['evidence_digest'], 'Source evidence mapping changed')
    vr.EvidenceCache(out / 'source_verification.json').check(sources, full=True)
    complete = vr.read(out / 'tree_build_complete.json')
    require(complete['configuration_sha256'] == build.PLAN and
            all(vr.sha(out / n) == h for n, h in complete['files'].items()), 'Incomplete tree build')
    bundle = vr.read(out / 'tree_bundle.json')
    final = vr.unseal(out / 'tree_progress.json')
    require(final['binding'] == vr.digest([bundle, cfg]) and final['state']['phase'] == 'done', 'Wrong final state')
    organizer, receipts = replay(out, cfg, bundle, final['state'])
    products = organizer.products()
    catalog = products.pop('catalog')
    require(catalog == vr.read(out / 'materials/catalog.json') and
            products == vr.read(out / 'materials/tree_report.json'), 'Frozen products failed replay')
    isolation(out, catalog)
    sha = complete['files']['materials/catalog.json']
    latest = dict(accepted=True, model=cfg['transport']['model'], reference_profile=cfg['reference_profile'],
        configuration_sha256=build.PLAN, source_reviews=1952, source_cases=989,
        source_delivery_sha256=vr.sha(build.ROOT / 'construction/reference_delivery.json'),
        bundle_sha256=vr.sha(out / 'tree_bundle.json'), catalog_sha256=sha, counts=products['counts'],
        tree_report_sha256=complete['files']['materials/tree_report.json'], checked_responses=len(receipts),
        receipts_digest=vr.digest(receipts), tree_isolation_sha256=vr.sha(out / 'tree_isolation.json'),
        research_scope='Experimental rule tree. Model-generated content has not been individually certified.')
    root = build.node.host.ROOT / 'catalogs'
    target = root / '120b_reference' / (sha + '.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temp = target.with_suffix('.tmp')
        shutil.copyfile(out / 'materials/catalog.json', temp)
        require(vr.sha(temp) == sha, 'Publication copy changed')
        temp.replace(target)
    require(vr.sha(target) == sha, 'Published catalog collision')
    pipeline.immutable(out / 'publication.json', latest)
    vr.atomic(root / 'latest_120b_tree.json', latest)
    require(current_catalog(root) == target, 'Latest catalog selection failed')
    vr.atomic(folder / 'published.json', dict(catalog_sha256=sha))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', type=int)
    parser.add_argument('--build-attempt', type=int, required=True)
    parser.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    out = build.OUT
    original = out / 'attempts' / str(args.build_attempt)

    def action(folder):
        while not (original / 'exit.json').exists():
            if (out / 'STOP').exists():
                raise RuntimeError('STOP requested')
            time.sleep(10)
        require(vr.read(original / 'exit.json')['code'] == 0, 'Build attempt failed')
        released = vr.read(original / 'release.json')
        require(not released['port_listeners'] and not released['owned_gpu_pids'] and not released['session_workers'], 'Build service not released')
        publish(out, folder)

    build.runtime.detached(out / 'publication', args.attempt, build.PLAN, action, args.confirm)


if __name__ == '__main__':
    main()
