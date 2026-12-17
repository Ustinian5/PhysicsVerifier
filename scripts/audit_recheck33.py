"""Replay sealed local rechecks, then attach the three historical reference panels."""
import argparse
from collections import Counter
from pathlib import Path
import time

from rule_framework.verified_resume import digest, read, sha
from scripts import run_recheck33 as job, score_recheck33 as scoring
from scripts.run_gpt_oss_selfcheck import parse_json

require, write = job.require, job.write


def replay_request(out, task, config):
    """Verify exact saved data after transfer as well as at its original server path."""
    _, _, _, msg, h, validate = task
    folder = out/'judgments'/h
    rec = read(folder/'result.json')
    files = {Path(k).name: v for k, v in rec['files'].items()}
    require(set(files) == {'request.json', 'raw.json', 'response.json'}
            and all(sha(folder/f) == v for f, v in files.items()), 'Request evidence changed')
    logged, raw, response = (read(folder/f) for f in ('request.json', 'raw.json', 'response.json'))
    cfg = dict(config, api_base=read(folder/'endpoint.json'))
    req, ids = logged['request'], raw['prompt_token_ids']
    require(cfg['api_base'] in job.run.model.URLS and rec['resampled'] is False
            and rec['binding'] == digest([msg, cfg['max_tokens'], digest(cfg)])
            and rec['input_sha256'] == digest(msg) and rec['configuration_sha256'] == digest(cfg)
            and req['messages'] == msg and digest(req) == logged['request_sha256'] and not req.get('tools')
            and all(req[k] == cfg[k] for k in ('model', 'temperature', 'top_p', 'reasoning_effort', 'max_tokens'))
            and raw['model'] == cfg['model'] and rec['effective_input']['sha256'] == digest(ids)
            and rec['effective_input']['token_count'] == len(ids) and raw['usage'] == rec['usage']
            and response['http_status'] == 200 and response['raw_sse_sha256'] == files['raw.json']
            and response['model_ids'] == [cfg['model']], 'Unexpected request or response')
    try:
        value = None if response.get('error') else validate(parse_json(response['content']))
    except (ValueError, KeyError, TypeError):
        value = None
    require(rec['value'] == value and rec['status'] == ('complete' if value else 'content_failure'),
            'Reparsed response differs')
    return value


def funnel(reports, first, second, answers, ref):
    """Classify disputes by correctness of each original nomination after unblinding."""
    targets = scoring.stats.targets
    counts = {stage: Counter() for stage in ('first', *job.ARMS)}
    for k, group in reports.items():
        expected = targets(ref[k])
        disputed = job.rules.challenges(group, first[k])
        for rid, item in group.items():
            wrong = (item['attribution'] == 'supported') != (rid in expected)
            kind = 'error' if wrong else 'correct'
            counts['first'][('disputed_' if rid in disputed else 'unchallenged_') + kind] += 1
            if rid not in disputed:
                continue
            for arm in job.ARMS:
                changed = (rid in targets(answers[arm][k])) != (item['attribution'] == 'supported')
                counts[arm][('reversed_' if changed else 'retained_') + kind] += 1
    for stage, values in dict(first=first, **second).items():
        counts[stage]['findings'] = Counter(v['finding'] if v else 'failure'
                                            for group in values.values() for v in group.values())
    return counts


def replay(out, packet, frozen, attempt):
    folder = out/'attempts'/str(attempt)
    sealed = read(out/'sealed.json')
    require(read(folder/'exit.json')['code'] == 0 and read(folder/'replay.json') == sealed == job.seal(out)
            and read(folder/'disconnect_acceptance.json')['configuration_sha256'] == sealed['freeze'],
            'Incomplete or changed inference')
    seen = set()

    def phase(_, tasks):
        for t in tasks:
            require(t[4] not in seen, 'Duplicate task')
            seen.add(t[4])
            yield replay_request(out, t, frozen['model'])

    second, (answers, fails) = job.collect(out, packet, frozen, phase)
    require({p.name for p in (out/'judgments').iterdir()} == seen and second == read(out/'second.json')
            and answers == read(out/'answers.json') and fails == read(out/'failures.json'), 'Changed output')
    rows, panel, _, prior, reports, _, _ = packet
    refs = read(out/'references.json')
    result = scoring.score(rows, panel, prior, answers, refs, fails)
    result['flow'] = funnel(reports, read(out/'first.json'), second, answers, refs['judge1'])
    result.update(sealed=sealed, requests=len(seen), disputes=read(out/'disputes.json')['pairs'])
    require(len(seen) == 288 + 2*result['disputes'], 'Unexpected call count')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('score', 'confirm', 'verify-local'))
    parser.add_argument('--inference', type=int, default=1)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.action == 'verify-local':
        out = job.ROOT
        packet, frozen = job.verify(out)
        result = replay(out, packet, frozen, args.inference)
        rec = out/'scoring'/'attempts'/str(args.attempt)
        require(result == read(out/'comparison.json') and read(rec/'exit.json')['code'] == 0
                and read(rec/'replay.json')['score'] == sha(out/'comparison.json'), 'Different score')
        print(sha(out/'comparison.json'), result['gates'])
        return
    path, _, guard = job.run.model.host()
    out = path.parent/job.NAME
    packet, frozen = job.verify(out)
    source = out/'attempts'/str(args.inference)
    dep = read(source/'disconnect_acceptance.json')
    require(dep['configuration_sha256'] == sha(out/'freeze.json') and dep['passed'], 'Wrong dependency')
    sig = digest([dep, sha(__file__), frozen['references']])

    def finish(folder):
        runtime = job.run.server.host.final.base.runtime
        while not (source/'exit.json').exists():
            require(not (out/'STOP').exists() and runtime.process_identity(dep['pid']) == dep['process_start'],
                    'Inference stopped before sealing')
            time.sleep(10)
        result = replay(out, packet, frozen, args.inference)
        write(out/'comparison.json', result)
        write(folder/'replay.json', dict(score=sha(out/'comparison.json'), code=sha(__file__),
                                         sealed=sha(out/'sealed.json')))

    job.run.runner.detached(out/'scoring', args.attempt, sig, finish, args.action == 'confirm', check_host=guard)


if __name__ == '__main__':
    main()
