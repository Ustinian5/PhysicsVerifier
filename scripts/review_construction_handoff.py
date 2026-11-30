"""Test whether a physics entry preserves the reviewed source error and its scope."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import httpx

from scripts import run_scoped_construction as build
from scripts.construction_quality_report import freeze, read, sha

pilot = build.pilot
OUT = build.ROOT / 'reviewed_handoff'
PROMPT = """Write a physics check for a different student's solution using this historical case. Read the question, the student's complete answer and the official reference. The two earlier reviews are proposals. Check which claim the student still endorses after any correction. If the stated historical finding misrepresents the answer, return null.

Use the counterexample review when choosing the scope. Apply the proposed check to the student's disputed operation and to a legitimate alternative in the same regime. If both pass, both fail, or you cannot distinguish them from the public physics, return null. Keep the physical assumptions that make the distinction true. Preserve a narrower condition when removing it admits a counterexample. An intermediate equation is optional when another route satisfies the question.

Write only the check that survives. Express it in quantities available in a new problem. In equivalence, explain which different solution the check accepts. Omit historical answer values and scoring instructions.

Return one English JSON object. Use entry: null for a case without a defensible transferable check. Otherwise entry contains title, conditions, invariant and equivalence."""


def archived_call(token):
    folder = build.ROOT / 'cache/items' / token
    body = read(folder / 'request.json')
    response = read(folder / 'result.json')
    if (pilot.vr.digest(body) != token or response['state'] != 'ok'
            or response['request_sha256'] != sha(folder / 'request.json')
            or response['raw_sha256'] != sha(folder / 'raw.json')):
        raise ValueError('Archived review or request changed')
    return body, response['output']


def paired_request(record, variant):
    witness_body, witness = archived_call(record['calls']['witness'])
    _, challenge = archived_call(record['calls']['challenge'])
    _, draft = archived_call(record['calls']['distill'])
    original, entry = archived_call(record['calls']['relation'])
    candidate = record['decisions'][variant]
    if (candidate['decision'] != 'transfer' or candidate['finding'] != witness['finding']
            or candidate['card'] != build.scope.relation_card(entry['entry'])
            or challenge['decision'] not in ('keep', 'narrow')):
        raise ValueError('Archived candidate is not bound to the reviewed case')
    historical = json.loads(witness_body['messages'][1]['content'])
    reviewed_card = challenge['card'] if challenge['decision'] == 'narrow' else draft['card']
    packet = dict(historical_source=historical, historical_finding=witness['finding'],
                  proposed_principle=witness['principle'], counterexample_review=challenge['reason'],
                  reviewed_check=reviewed_card)
    revised = deepcopy(original)
    revised['messages'][0]['content'] = PROMPT
    revised['messages'][1]['content'] = pilot.compact(packet)
    pilot.requests.assert_no_control_tokens(revised['messages'])
    return revised, challenge['decision']


def prepare():
    jobs, bodies = {}, {}
    for stage in ('library', 'measured_confirmation'):
        folder = build.ROOT / stage
        parent = read(folder / 'plan.json')
        variant = parent['variants'][0]
        for key in parent['roots']:
            path = folder / 'items' / key / 'result.json'
            record = read(path)
            candidate = record['decisions'][variant]
            if not candidate or candidate['decision'] != 'transfer':
                continue
            body, review = paired_request(record, variant)
            if stage == 'library' and review != 'narrow':
                continue
            if key in jobs:
                raise ValueError('Source cohorts overlap')
            jobs[key] = dict(stage=stage, review=review, source_record=sha(path),
                             original_request=record['calls']['relation'], request=pilot.vr.digest(body))
            bodies[key] = body
    if len(jobs) != 16 or sum(row['stage'] == 'measured_confirmation' for row in jobs.values()) != 13:
        raise ValueError('Expected all 13 fresh-cohort drafts and all 3 narrowed development drafts')
    spec = dict(jobs=jobs, prompt=PROMPT, model=pilot.MODEL, date=pilot.DATE, runner=sha(Path(__file__)),
                scope='Diagnostic replay of known historical cases. No scored test item or reviewer annotation in the request.',
                criterion='Assess every entry against the original answer and a valid alternative. Report erroneous inclusions and useful losses. This development sample cannot qualify the full libraries or establish verifier F1.')
    freeze(OUT / 'plan.json', spec)
    return spec, bodies


def execute(offline):
    from transformers import AutoTokenizer

    pilot.node.node()
    spec, bodies = prepare()
    signature = sha(OUT / 'plan.json')
    with pilot.final.base.r.run_lock(OUT / 'active.lock'):
        if not offline:
            if (OUT / 'summary.json').is_file():
                return
            pilot.final.base.runtime.wait_detached(OUT, signature)
        tokenizer = AutoTokenizer.from_pretrained(pilot.node.host.HOT / 'models/gpt-oss-120b', local_files_only=True)

        def run_jobs(keys, url):
            with httpx.Client(trust_env=False) as client:
                def write_entry(key):
                    token = spec['jobs'][key]['request']
                    dest = OUT / 'entries' / key
                    pilot.one(dest, (token, bodies[key]), client, url, tokenizer, build.scope.validate_relation, OUT / 'STOP')
                    result_file = dest / 'items' / token / 'result.json'
                    result = read(result_file)
                    entry = result['output']['entry'] if result['state'] == 'ok' else None
                    freeze(dest / 'card.json', dict(state=result['state'], card=build.scope.relation_card(entry) if entry else None,
                                                    source_record=spec['jobs'][key]['source_record'], result_sha256=sha(result_file)))

                with ThreadPoolExecutor(max_workers=3) as pool:
                    list(pool.map(write_entry, keys))

        if offline:
            run_jobs(spec['jobs'], '')
        else:
            pending = [key for key in spec['jobs'] if not (OUT / 'entries' / key / 'card.json').exists()]
            if pending:
                service = OUT / 'service_run'
                service.mkdir(exist_ok=True)
                with build.replica_service(service, 7, 18337, OUT / 'STOP', signature, pilot.DATE) as url:
                    run_jobs(pending, url)
        receipts = {key: sha(OUT / 'entries' / key / 'card.json') for key in spec['jobs']}
        freeze(OUT / 'summary.json', dict(plan_sha256=signature, files=receipts))
        if offline:
            freeze(OUT / 'offline_replay.json', dict(plan_sha256=signature, files=receipts, new_model_calls=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'confirm', 'run', 'replay'))
    action = parser.parse_args().action
    if action == 'prepare':
        prepare()
    elif action == 'confirm':
        pilot.node.confirm(OUT, sha(OUT / 'plan.json'))
    else:
        execute(offline=action == 'replay')
