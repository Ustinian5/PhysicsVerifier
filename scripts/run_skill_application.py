"""Ground the verbatim historical check in the student's assertions and test it."""
import argparse
import fcntl
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from rule_framework import skill_application as method
from scripts import compile_source_skill_operations as compiler
from scripts import run_bound_skill_trial as previous


trial = previous.trial
read, sha, freeze, require = trial.read, trial.sha, trial.freeze, trial.require
SPEC = trial.SPEC_PATH.with_name('skill_application.json')
FILES = (*previous.CODE, Path(compiler.__file__), Path(__file__), Path(method.__file__), SPEC)


def setup(base, cohort):
    parent = base/'grounded_skill_trial'/'source_bound'/cohort
    inherited = read(parent/'plan.json')
    folder = base/'grounded_skill_trial'/'application'/cohort
    for name in ('public', 'assignments'):
        path = parent/(name + '.json')
        require(sha(path) == inherited[name], f'Changed {name}')
        freeze(folder/path.name, read(path))
    source = base/'expert_skill_trial/banks.json'
    require(sha(source) == trial.SPEC['bank_sha256'], 'Different archived skill bank')
    bank = read(source)
    for item in read(folder/'assignments.json').values():
        require(item['skill'] == bank[item['job']]['expert']['skills'][0], 'Archived skill changed')
    freeze(folder/'plan.json', dict(inherited, source_protocol=read(SPEC), parent_plan=sha(parent/'plan.json'),
                                    code={p.name:sha(p) for p in FILES}))
    return folder


def self_plan(folder, messages, config, ctx):
    key = trial.digest(messages)
    path = folder/'operations'/key
    cached = folder.parent.parent/'source_bound'/folder.name/'operations'/key
    locks = folder/'locks'
    locks.mkdir(exist_ok=True)
    with (locks/key).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path.parent.mkdir(exist_ok=True)
        if not path.exists() and (cached/'result.json').is_file():
            path.symlink_to(cached.resolve(), target_is_directory=True)
        result = trial.infer(folder, path, messages, previous.method.operation, config, ctx)
        plan = result['value']
        if plan is None:
            raw = read(path/'response.json')
            if not raw.get('error'):
                try:
                    plan = compiler.source_operation(trial.judge.base.r.parse_json(raw['content']))
                except (ValueError, TypeError, KeyError):
                    pass
    return plan, path


def inspect_case(job, *, folder, config):
    sid, arm, record, assignment = job
    ctx = SimpleNamespace(tokenizer=trial.prior.tok, client=trial.prior.client)
    row, anchor = record['target'], record['anchor']
    plan, first = self_plan(folder, previous.plan_message(row, arm, assignment), config, ctx)
    if arm == 'skill':
        check = assignment['skill']
        terms = (assignment.get('source_operation') or {}).get('terms', [])
    else:
        check = plan
        terms = (plan or {}).get('terms', [])
    lines = row['prediction'].splitlines()
    packet = dict(assigned_check=check, evidence_index=method.evidence_index(lines, terms), **trial.method.target(row, anchor))
    path = folder/'checks'/sid/arm
    located = trial.infer(folder, path/'bind', trial.method.messages(method.BIND, packet), partial(method.parse_test, lines=lines), config, ctx)
    test = located['value']
    calculated = method.comparison(test)
    decision = trial.infer(folder, path/'decide', trial.method.messages(method.DECIDE, dict(packet, proposed_test=test, calculated=calculated)), trial.method.verdict, config, ctx)
    verdict = decision['value'] or {}
    diagnosis = method.publish(test, calculated, verdict) if check else None
    paths = (first, path/'bind', path/'decide')
    return sid, arm, dict(failed=not check or located['status']!='complete' or decision['status']!='complete',
                         diagnosis=diagnosis, binding=test, calculator=calculated, decision=verdict,
                         request_hashes=[sha(p/'request.json') for p in paths], raw_hashes=[sha(p/'raw.json') for p in paths])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'confirm', 'run', 'verify'))
    parser.add_argument('cohort', choices=tuple(previous.SPEC['ports']))
    parser.add_argument('--base', type=Path, default=trial.prior.OUT.parent)
    args = parser.parse_args()
    if args.action == 'prepare':
        print(setup(args.base, args.cohort))
    elif args.action == 'confirm':
        folder = args.base/'grounded_skill_trial'/'application'/args.cohort
        trial.prior.study.t.p.final.confirm(folder, sha(folder/'plan.json'))
    else:
        cards = (6, 4, 5, 7) if args.cohort == 'direct' else (7, 5, 4, 6)
        trial.run(args.base, args.cohort, args.action=='run', prepare_trial=setup, checker=inspect_case,
                  files=FILES, port=previous.SPEC['ports'][args.cohort], cards=cards)
