"""Recover equivalent binding encodings from frozen responses and replay only dependent decisions."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from scripts import run_skill_application as app


trial, method = app.trial, app.method
read, sha, freeze, require = app.read, app.sha, app.freeze, app.require
SPEC = app.SPEC.with_name('skill_application_normalization.json')
FILES = (*app.FILES, Path(__file__), SPEC)


def recover(value, lines):
    if not isinstance(value, dict) or value.get('status') != 'test':
        return None
    value = dict(value)
    independent = value.get('independent_check')
    if isinstance(independent, dict) and value.get('kind') == 'numeric':
        for key in ('observed', 'expected', 'tolerance'):
            if key not in independent or (key in value and value[key] != independent[key]):
                return None
            value[key] = independent[key]
        # The numerical calculation itself is the independent comparison.
        value['independent_check'] = str(independent['expected'])
    for key in ('observed', 'expected', 'tolerance'):
        x = value.get(key)
        if type(x) is int or (type(x) is float and math.isfinite(x)):
            value[key] = str(x)
    missing_basis = 'basis' not in value
    if missing_basis:
        value['basis'] = value.get('assumptions')
    try:
        test = method.parse_test(value, lines)
    except ValueError:
        return None
    if missing_basis:
        del test['basis']
    return test


def setup(base, cohort):
    original = base/'grounded_skill_trial'/'application'/cohort
    verified = read(original/'verification.json')
    for name in ('publication', 'plan', 'assignments', 'readout'):
        require(verified[name] == sha(original/(name+'.json')), 'Primary verification changed')
    folder = original/'decoded'
    plan = read(original/'plan.json')
    require(plan['public'] == sha(original/'public.json'), 'Different submitted papers')
    for name in ('public.json', 'assignments.json'):
        freeze(folder/name, read(original/name))
    freeze(folder/'plan.json', dict(plan, normalization=sha(SPEC), primary_verification=sha(original/'verification.json'),
                                    code={p.name:sha(p) for p in FILES}))
    recovered = {}
    papers = read(folder/'public.json')
    for sid, arms in read(original/'publication.json').items():
        for arm, row in arms.items():
            if row['binding'] is not None:
                continue
            where = original/'checks'/sid/arm/'bind'
            require(sha(where/'raw.json') == row['raw_hashes'][1], 'Different binder response')
            response = read(where/'response.json')
            if response.get('error'):
                continue
            try:
                value = trial.judge.base.r.parse_json(response['content'])
            except (ValueError, TypeError):
                continue
            test = recover(value, papers[sid]['target']['prediction'].splitlines())
            if test:
                recovered.setdefault(sid, {})[arm] = test
    freeze(folder/'recovered.json', recovered)
    for original_judge in (original/'blind_judge/judgments').glob('*/result.json'):
        dest = folder/'blind_judge/judgments'/original_judge.parent.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(original_judge.parent.resolve(), target_is_directory=True)
    return folder


def inspect_case(job, *, folder, config):
    sid, arm, _, _ = job
    original = folder.parent
    old = read(original/'publication.json')[sid][arm]
    test = read(folder/'recovered.json').get(sid, {}).get(arm)
    if test is None:
        return sid, arm, old
    recorded = original/'checks'/sid/arm/'decide'/'request.json'
    require(sha(recorded) == old['request_hashes'][-1], 'Different decision input')
    messages = read(recorded)['request']['messages']
    require(messages[0]['content'] == method.DECIDE, 'Decision instructions changed')
    packet = json.loads(messages[1]['content'])
    require(packet['proposed_test'] is None and not packet['calculated'], 'A previously completed test cannot be replaced')
    computed = method.comparison(test)
    packet.update(proposed_test=test, calculated=computed)
    path = folder/'checks'/sid/arm/'decide'
    ctx = SimpleNamespace(tokenizer=trial.prior.tok, client=trial.prior.client)
    response = trial.infer(folder, path, trial.method.messages(method.DECIDE, packet), trial.method.verdict, config, ctx)
    decision = response['value'] or {}
    diagnosis = method.publish(test, computed, decision) if packet['assigned_check'] else None
    return sid, arm, dict(old, failed=not packet['assigned_check'] or response['status']!='complete', diagnosis=diagnosis,
                          binding=test, calculator=computed, decision=decision,
                          request_hashes=[*old['request_hashes'][:2], sha(path/'request.json')], raw_hashes=[*old['raw_hashes'][:2], sha(path/'raw.json')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'confirm', 'run', 'verify'))
    parser.add_argument('cohort', choices=tuple(app.previous.SPEC['ports']))
    parser.add_argument('--base', type=Path, default=trial.prior.OUT.parent)
    args = parser.parse_args()
    folder = setup(args.base, args.cohort)
    recoveries = read(folder/'recovered.json')
    if args.action == 'prepare':
        print(sum(map(len, recoveries.values())), 'recoverable bindings')
    elif not recoveries:
        primary = folder.parent
        freeze(folder/'readout.json', read(primary/'readout.json'))
        freeze(folder/'verification.json', dict(identical_to_primary=True, additional_model_calls=0,
               primary_verification=sha(primary/'verification.json'), readout=sha(folder/'readout.json'), plan=sha(folder/'plan.json')))
        print('All original decisions reused')
    elif args.action == 'confirm':
        trial.prior.study.t.p.final.confirm(folder, sha(folder/'plan.json'))
    else:
        cards = (6, 4, 5, 7) if args.cohort=='direct' else (7, 5, 4, 6)
        trial.run(args.base, args.cohort, args.action=='run', prepare_trial=setup, checker=inspect_case,
                  files=FILES, port=app.previous.SPEC['ports'][args.cohort], cards=cards)
