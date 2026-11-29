"""Compare paired, saved label-only and full-reference first reviews without model calls."""
import argparse
import json
from collections import Counter
from pathlib import Path

from rule_framework import verified_resume as vr
from scripts import run_corrected_extraction as extraction


def first_request(folder, row, prompt):
    sid = row['id']
    path = folder/'experiences'/(sid+'.json')
    record = vr.read(path)
    attempts = record['evidence']
    extraction.require(record['id'] == sid and 1 <= len(attempts) <= 2 and
                       all(vr.sha(folder/ev['file']) == ev['sha256'] for ev in attempts),
                       'First-review evidence changed for '+sid)
    evidence = attempts[0]
    raw_path = folder/evidence['file']
    raw = vr.read(raw_path)
    request = raw['request']
    messages = request['messages']
    extraction.require(raw['status'] == 'received' and raw['response']['model'] == request['model']
                       and len(messages) == 2 and messages[0] == {'role':'system', 'content':prompt}
                       and messages[1]['role'] == 'user', 'Unexpected first-review request for '+sid)
    fields = json.loads(messages[1]['content'])
    extraction.require(fields['sample_id'] == sid and fields['question'] == row['question']
                       and fields['prediction_lines'] == [dict(line=i, text=text) for i, text in
                                                          enumerate(row['prediction'].splitlines(keepends=True), 1)],
                       'First review received a different question or answer for '+sid)
    if record['value'] is None:
        extraction.require(bool(record['error']), 'Unexplained invalid review for '+sid)
        status = 'invalid'
    else:
        status = record['value']['semantic_audit']['status']
        extraction.require(status in ('no_error_found', 'error_found', 'uncertain')
                           and record['value']['sample_id'] == sid, 'Invalid normalized review for '+sid)
    return fields, {k:v for k,v in request.items() if k != 'messages'}, dict(
        status=status, normalized_sha256=vr.sha(path), first_request_record_sha256=evidence['sha256'])


def compare(root, limit):
    label, full = root/'formal/construction', root/'full_reference_units/construction'
    archived = root/'construction/plan.json'
    old_plan, new_plan = [vr.read(f/'plan.json') for f in (label, full)]
    old, new = old_plan['configuration'], new_plan['configuration']
    actual = vr.read(archived)
    extraction.require(all(vr.digest(p['configuration']) == p['configuration_sha256']
                           for p in (old_plan, new_plan, actual))
                       and Path(old['archived_review_plan']).resolve() == archived.resolve()
                       and old['archived_configuration_sha256'] == actual['configuration_sha256'],
                       'Unbound label-only original')
    shared = ('model','model_files','fixed_date','max_tokens','reasoning_effort','source_plan_sha256',
              'evidence_sha256','skeleton_sha256','build_scope_sha256','max_rules_per_sample','structural_repair_rounds')
    extraction.require(all(new[k] == old[k] == actual['configuration'][k] for k in shared)
                       and new['rule_schema'] == old['rule_schema']
                       and new['reference_profile'] == extraction.REFERENCE_PROFILE,
                       'Different first-review population, model, or settings')
    previous, current = [vr.read(f/'inputs.json') for f in (label, full)]
    receipt = vr.read(full.parent/'reference_inputs.json')
    projection = [dict(r, official_reference={k:r['official_reference'][k] for k in ('label','original_location')})
                  for r in current]
    extraction.require(projection == previous and vr.digest(previous) == old['inputs_sha256'] ==
                       receipt['old_visible_inputs_sha256'] and vr.digest(current) == new['inputs_sha256'] ==
                       receipt['full_inputs_sha256'] and len(current) == len({r['id'] for r in current}) ==
                       receipt['reviewable'] == 1952, 'Frozen samples, references, or source order changed')
    total = len(current) if limit is None else limit
    extraction.require(0 < total <= len(current), 'Invalid frozen prefix size')
    prompts = [actual['configuration']['audit_system_prompt'], new['audit_system_prompt']]
    records, transitions = [], Counter()
    original_fields = {'sample_id','question','prediction_lines','topics','max_rules_per_sample',extraction.en.EXAM_REFERENCE}
    for left, right in zip(previous[:total], current[:total]):
        a, params_a, before = first_request(label, left, prompts[0])
        b, params_b, after = first_request(full, right, prompts[1])
        reference = extraction.reference_fields(right['official_reference'])
        extra = set(reference) - {extraction.en.EXAM_REFERENCE}
        extraction.require(params_a == params_b and params_a['model'] == new['model'] and set(a) == original_fields
                           and {k:v for k,v in b.items() if k not in extra} == a
                           and all(b.get(k) == v for k,v in reference.items()),
                           'Actual model parameters or visible fields differ beyond the declared change for '+left['id'])
        transitions[before['status'],after['status']] += 1
        records.append(dict(id=left['id'], label_only=before, full_reference=after))
    return dict(registered=receipt['registered'], reviewable=len(current), compared=total, full_population=total==len(current),
                scope='Published first-review outcomes; downstream checking performance requires blind evaluation.',
                label_only_plan_sha256=vr.sha(archived), label_only_release_sha256=vr.sha(label/'plan.json'),
                full_reference_plan_sha256=vr.sha(full/'plan.json'), actual_prompt_digests=list(map(vr.digest,prompts)),
                same_system_prompt=prompts[0]==prompts[1], transitions=[
                    dict(label_only=a,full_reference=b,count=n) for (a,b),n in sorted(transitions.items())],
                paired_ids_sha256=vr.digest([r['id'] for r in records]), records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='english_blind_verifier evidence root on the server')
    parser.add_argument('--first', type=int, help='Use this frozen-order prefix, including invalid reviews')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = compare(args.root.resolve(), args.first)
    if args.output:
        vr.atomic(args.output, result)
    print(json.dumps({k:v for k,v in result.items() if k != 'records'}, ensure_ascii=False))
