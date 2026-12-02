"""Freeze reference-bound same-paper author inputs and produce independent Codex reviews."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from scripts import author_codex_crosscheck as author
from scripts import run_corrected_extraction as extraction
from scripts import run_step_exam_reference as archive
from scripts.run_final_answer_revision import base

read, freeze, sha, digest, require = author.read, author.freeze, author.sha, author.digest, author.require
REPO = Path(__file__).resolve().parents[1]
BASE = REPO / 'results/qwen30b_step_verifier'
ENGLISH = BASE / 'english_blind_verifier'
PREVIOUS = ENGLISH / author.NAME
STUDY = 'expert_case_controls'
SAME = ENGLISH / STUDY / 'same'


def same_inputs():
    original = BASE / 'aligned_old99/evaluation/inputs.json'
    require(sha(original) == archive.frozen.INPUTS, 'Frozen target submissions changed')
    targets = [r['target'] for r in read(author.SPEC)['pairs']]
    rows = {r['id']:r for r in read(original) if r['id'] in targets}
    data = REPO / 'data/combined_language_only.json'
    provenance = read(BASE / 'step_exam_reference/source_answers.json')
    require(sha(data) == provenance['dataset_sha256'] == archive.DATA_SHA, 'Combined Language changed')
    registration = read(PREVIOUS / 'registration.json')
    exemplar = next(iter(registration['inputs']))
    example = PREVIOUS / 'inputs' / (exemplar + '.json')
    require(sha(example) == registration['inputs'][exemplar], 'Source-author template changed')
    body = read(example)
    template = json.loads(body['input'][0]['content'])
    todo = {}
    locations = {}
    for sid in targets:
        ref = provenance['answers'][sid]
        require(digest(rows[sid]) == ref['input_sha256'], 'Frozen target does not match source mapping')
        todo.setdefault(ref['rollout'], []).append((sid, ref))
    for batch in archive.iter_rollout_batches(data):
        for sid, ref in todo.pop(batch['rollout_id'], []):
            raw = batch['samples'][ref['position']]
            row = rows[sid]
            require(raw['index'] == ref['index'] and raw['label'] == ref['label'] and
                    archive.question_key(archive.extract_question(raw)) == archive.question_key(row['question']),
                    'Wrong official solution or target')
            meta = raw['metadata']
            reference = dict(label=raw['label'], context=meta['context'], marking=meta['marking'])
            if any((u or '').strip() for u in (meta.get('unit') or [])):
                reference['unit'] = meta['unit']
            fields = dict(sample_id=sid, question=row['question'], topics=template['topics'],
                          max_rules_per_sample=template['max_rules_per_sample'],
                          prediction_lines=[dict(line=i,text=s) for i,s in
                                            enumerate(row['prediction'].splitlines(keepends=True),1)])
            fields.update(extraction.reference_fields(reference))
            content = json.dumps(fields, ensure_ascii=False, sort_keys=True).replace('<|', '\\u003c|')
            freeze(SAME/'inputs'/(sid+'.json'), dict(body,input=[dict(role='user',content=content)]))
            locations[sid] = {k:ref[k] for k in ('source_id','rollout','index','position','input_sha256')}
        if not todo:
            break
    require(set(locations) == set(targets), 'Incomplete same-paper cohort')
    freeze(SAME/'registration.json', dict(inputs={s:sha(SAME/'inputs'/(s+'.json')) for s in targets},
           dataset=archive.DATA_SHA, template=sha(example), target_input=sha(original), locations=locations))


def review_all(out, jobs):
    registry = read(out/'registration.json')['inputs']
    with base.r.run_lock(out/'authors.lock'), ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda sid: author.review(out,sid), registry))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('pack-same','author'))
    parser.add_argument('--output', type=Path, default=SAME)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    if args.action == 'pack-same':
        same_inputs()
    else:
        review_all(args.output.resolve(), args.jobs)
