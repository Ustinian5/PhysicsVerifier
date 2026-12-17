"""One local two-pass review of the frozen majority + attribution decisions.

References are not loaded by this program. Score only after the outputs are sealed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
import time

from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import inputs_recheck33 as inputs, recheck_claims33 as rules, run_review33 as previous

run = previous.run
require, write, SEED = run.require, run.write, run.base.SEED
NAME = 'local_judge33_recheck_20261217'
ROOT = Path('results') / NAME
ARMS = ('main', 'control')
DESIGN = '2c4b8393277a8528f01b74ee6a0dda316790ea7b854e9b8ad1dad69cbf7e357f'
PROMPTS = '9645156d318489c101f3d8d1b8bab62f9fa2d2441840ad8baffdd3797a691c1e'


def schedule(packet, first=None):
    """Freeze all message hashes before inference, then subset only by first-pass disputes."""
    rows, panel, _, _, reports, nearby, _ = packet
    pairs = [(k, rid) for k, group in reports.items() for rid in group]
    pairs.sort(key=lambda pair: digest([SEED, *pair]))
    if first is not None:
        require(first.keys() == reports.keys(), 'Missing first readings')
        disputed = {k: rules.challenges(group, first[k]) for k, group in reports.items()}
        pairs = [(k, rid) for k, rid in pairs if rid in disputed[k]]
    jobs = []
    for k, rid in pairs:
        for stage in (('first',) if first is None else ARMS):
            msg = inputs.messages(rows, panel, reports, nearby, k, rid, stage)
            h = digest([k, rid, stage, msg])
            jobs.append((k, stage, rid, msg, h, rules.validate))
    return jobs


def order(jobs):
    return [[k, rid, stage, h] for k, stage, rid, _, h, _ in jobs]


def plan(packet):
    rows, panel, vote, prior, reports, nearby, evidence = packet
    require(digest(packet) == '4e4c8c13005f5dd36489a339ae22e40d0aa0401a835d59e153da97b99b03223a'
            and len(rows) == 33 and sum(len(row['roots']) for row in rows) == 127
            and len(panel['jobs']) == 297 and sum(map(bool, reports.values())) == 234
            and panel['jobs'].keys() == vote.keys() == prior.keys() == reports.keys() == nearby.keys(),
            'Different baseline')
    # Force every original pairing into a hypothetical second pass to bind both
    # possible inputs. This is only a hash inventory, never a model request.
    opposite = {}
    for k, group in reports.items():
        require(rules.original.stats.targets(vote[k]) == group.keys() == nearby[k].keys(),
                'Different nominations')
        opposite[k] = {rid: dict(reading='shape', check='shape',
                                 finding='different' if item['attribution'] == 'supported' else 'identified')
                       for rid, item in group.items()}
    first, potential = schedule(packet), schedule(packet, opposite)
    require(len(first) == 288 and len(potential) == 576 and len({t[4] for t in first + potential}) == 864,
            'Invalid input inventory')
    cfg = run.base.backend.contract()
    require(digest(cfg) == run.model.direct.JUDGE and cfg['max_tokens'] == 4096
            and sha(rules.__file__) == PROMPTS and run.WORKERS == 8 and SEED == 20261216,
            'Different prompts or runtime')
    cfg.pop('calls_per_unique_diagnosis')
    cfg.update(protocol='majority_attribution_local_recheck_v1', serving=run.CONFIG,
               instruction=dict(first=rules.FIRST, second=rules.SECOND), calls_per_scheduled_input=1)
    files = (__file__, inputs.__file__, rules.__file__, rules.original.__file__, run.__file__,
             previous.__file__, run.base.__file__, run.policy.__file__, run.transport.__file__,
             'scripts/score_recheck33.py', 'scripts/score_review33.py', 'scripts/score_local_judge33.py',
             'scripts/score_context33.py')
    return dict(packet=digest(packet), history=evidence, design=DESIGN, model=cfg, seed=SEED,
                study=run.read_plan_rules(), primary=['main', 'prior'], auxiliary=['main', 'control'],
                first=order(first), potential=order(potential), references=previous.REFERENCE,
                code={Path(f).name: sha(f) for f in files})


def verify(out):
    packet, frozen = read(out/'packet.json'), read(out/'freeze.json')
    require(plan(packet) == frozen, 'Inputs, execution code or configuration changed')
    return packet, frozen


def prepare():
    packet = inputs.load()
    ROOT.mkdir(exist_ok=True)
    write(ROOT/'packet.json', packet)
    write(ROOT/'freeze.json', plan(read(ROOT/'packet.json')))
    verify(ROOT)
    print('288 nominations verified', sha(ROOT/'freeze.json'))


def decide(packet, first, second):
    rows, panel, vote, prior, reports, _, _ = packet
    answers, failures = {}, {}
    require(set(second) == set(ARMS), 'Missing arm')
    for name, reviews in second.items():
        require(reviews.keys() == reports.keys() == first.keys(), 'Missing diagnosis')
        answers[name], failures[name] = {}, []
        for k, spec in panel['jobs'].items():
            answers[name][k] = rules.resolve(rows[spec['i']-1], vote[k], prior[k], reports[k], first[k], reviews[k])
            if None in first[k].values() or None in reviews[k].values():
                failures[name].append(k)
        failures[name].sort()
    return answers, failures


def collect(out, packet, frozen, phase):
    """Bind the first pass before dispatching any second reading. Also used by the offline audit."""
    def empty():
        return {k: {} for k in packet[1]['jobs']}
    first, second = empty(), {name: empty() for name in ARMS}
    jobs = schedule(packet)
    require(order(jobs) == frozen['first'], 'First order drift')
    for (k, _, rid, _, _, _), value in zip(jobs, phase('first', jobs), strict=True):
        first[k][rid] = value
    follow = schedule(packet, first)
    selected = {j[4] for j in follow}
    require(order(follow) == [entry for entry in frozen['potential'] if entry[-1] in selected],
            'Changed second readings')
    write(out/'first.json', first)
    write(out/'disputes.json', dict(first=digest(first), pairs=len(follow)//2, order=order(follow)))
    for (k, name, rid, _, _, _), value in zip(follow, phase('second', follow), strict=True):
        second[name][k][rid] = value
    return second, decide(packet, first, second)


def seal(out):
    return {name: sha(out/(name+'.json')) for name in
            ('freeze', 'packet', 'first', 'disputes', 'second', 'answers', 'failures')}


def execute(out, folder, on13, sig, packet, frozen):
    import httpx
    cfg = frozen['model']
    with ExitStack() as stack:
        connection = None

        def phase(name, jobs):
            nonlocal connection
            todo = [j for j in jobs if not (out/'judgments'/j[4]/'result.json').exists()]
            n = len(jobs)-len(todo)

            def status():
                atomic(out/'progress.json', dict(stage=name, completed=n, total=len(jobs), unix=time.time()))
                if n % 25 == 0 or n in (1, len(jobs)):
                    print(name, n, '/', len(jobs), flush=True)

            status()
            if todo:
                if connection is None:
                    path, ctx = previous.service(folder, on13, out/'STOP', sig, parallel=True)
                    tokenizer = run.Tokenizer(path)
                    connection = (stack.enter_context(ctx), stack.enter_context(httpx.Client(trust_env=False)),
                                  tokenizer)
                with ThreadPoolExecutor(run.WORKERS) as pool:
                    pending = [pool.submit(run.request, out, task, cfg, *connection) for task in todo]
                    try:
                        for future in as_completed(pending):
                            future.result()
                            n += 1
                            status()
                    finally:
                        for future in pending:
                            future.cancel()
            for task in jobs:
                saved = run.request(out, task, cfg)
                yield saved if 'finding' in saved else None

        second, (answers, failures) = collect(out, packet, frozen, phase)
    if connection is not None:
        released = read(folder/'release.json')
        require(not released['owned_gpu_pids'] and not released['session_workers']
                and not any(released['gauges'].values()), 'GPU release incomplete')
    for key, value in (('second', second), ('answers', answers), ('failures', failures)):
        write(out/(key+'.json'), value)
    require(sig == sha(out/'freeze.json'), 'Different freeze')
    sealed = seal(out)
    write(out/'sealed.json', sealed)
    write(folder/'replay.json', sealed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'verify', 'run', 'confirm'])
    p.add_argument('--attempt', type=int, default=1)
    args = p.parse_args()
    if args.action == 'prepare':
        return prepare()
    path, on13, guard = run.model.host()
    out = path.parent / NAME
    packet, frozen = verify(out)
    sig = sha(out/'freeze.json')
    if args.action == 'verify':
        if on13:
            run.concurrency(run.runner.node.launcher()[1])
        else:
            host = run.server.host
            run.concurrency(host.service_script(read(host.OUT/'plan.json')['configuration'])[0])
        print(sig)
        return
    run.runner.detached(out, args.attempt, sig, lambda f: execute(out, f, on13, sig, packet, frozen),
                        args.action == 'confirm', check_host=guard)


if __name__ == '__main__':
    main()
