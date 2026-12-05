"""Prepare the two-arm pilot offline; measure() is the entry point for a detached server runner."""
import argparse
import json
import os
from pathlib import Path

from rule_framework.organization_followup import FamilyScreen
from rule_framework.verified_resume import digest, read, sha
from scripts import materialize_expert_skill_cohort as cohort
from scripts import run_final_answer_revision as transport
from scripts import run_gpt_oss_selfcheck as checker
from scripts import run_step_line_judge as judge
from scripts.score_step_exam_reference import paired_f1
from scripts.step_judge_release import assess


DESIGN = cohort.PROJECT / 'experiments/skill_single_pass'
ARMS = ('pure', 'skill')


def historical_cards(results, pairs, targets):
    blind = results / 'english_blind_verifier'
    expert = blind / 'expert_skill_trial'
    bank = read(expert / 'banks.json')
    routes = {(r['job'], r['source']) for r in read(expert / 'routes.json').values()}
    allowed = {r['id'] for r in read(blind / 'build_scope_audit.json')['source_rows']
               if r['disposition'] == 'full_question'}
    excluded = read(blind / 'gold_principle_trial/source_isolation_exclusions.json')
    screen = FamilyScreen([dict(id=sid, **row['target_submission']) for sid, row in targets.items()])
    cards = {}
    for pair in pairs:
        job, source = pair['skill_job'], pair['source_id']
        author = bank[job]['expert']
        card, = author['skills']
        if (set(card) != {'title', 'text'} or digest(card) != pair['skill_sha256']
                or (job, source) not in routes or source not in allowed or source in excluded):
            raise ValueError(f'Invalid historical skill or source: {job}')
        if job in cards:
            continue
        packet = read(expert / 'writer_inputs' / f'{job}.json')
        if (digest(packet) != job or author != read(expert / 'authoring/expert' / f'{job}.json')
                or (author['model'], author['status'], author['source']) != ('gpt-6.2-astra', 'complete', job)):
            raise ValueError(f'Historical authoring evidence differs: {job}')
        submission = packet['historical_record']['historical_submission']
        visible = dict(id=source, question=submission['question'],
                       context=submission.get('Background from the construction problem source', ''),
                       prediction=''.join(line['text'] for line in submission['prediction_lines']),
                       answer='\n'.join(submission['Official exam reference answer for the current problem']))
        if screen.matches(visible) or source in {p.get('target_source_id') for p in pairs}:
            raise ValueError(f'Historical source overlaps the held-out set: {source}')
        cards[job] = card
    return cards


def request_body(protocol, prompt, target, cards):
    payload = dict(target_submission={k: target[k] for k in ('question', 'context', 'prediction')},
                   historical_skills=cards)
    data = json.dumps(payload, ensure_ascii=False).replace('<|', '\\u003c|')
    messages = [dict(role='system', content=prompt), dict(role='user', content=data)]
    checker.assert_no_control_tokens(messages)
    return dict(model=protocol['model'], messages=messages, temperature=0, top_p=1,
                max_tokens=protocol['max_tokens'], stream=False, return_token_ids=True, reasoning_effort='medium')


def prepare(results):
    protocol = read(DESIGN / 'protocol.json')
    if sha(cohort.REGISTER) != protocol['selection_sha256']:
        raise ValueError('The underlying six-paper selection changed')
    base = cohort.materialize(results)
    pure, reference = read(base / 'pure.json'), read(base / 'judge.json')
    original = read(cohort.REGISTER)['pairs']
    pairs = [*original, *protocol['additional_pairs']]
    cards = historical_cards(results, pairs, pure)
    prompt = (DESIGN / 'checker.txt').read_text(encoding='utf-8').strip()
    out = base / 'protocol'
    requests, designated = {}, {}
    for index, primary in enumerate(original):
        sid = primary['target_id']
        selected = sorted((p for p in pairs if p['target_id'] == sid), key=lambda p: p['skill_job'])
        jobs = [p['skill_job'] for p in selected]
        roots = {r['root_id'] for r in reference[sid]['active_reference_roots']}
        designated[sid] = sorted({p['designated_root'] for p in selected})
        if len(set(jobs)) != len(jobs) or not set(designated[sid]) <= roots:
            raise ValueError(f'Duplicate skill or missing active root: {sid}')
        # Counterbalance service order. Each body is a separate, stateless conversation.
        for arm in (ARMS if index % 2 == 0 else reversed(ARMS)):
            sent = [] if arm == 'pure' else [cards[job] for job in jobs]
            requests[sid, arm] = request_body(protocol, prompt, pure[sid]['target_submission'], sent)
    if len(requests) != 2 * len(pure) or set(pure) != {p['target_id'] for p in pairs}:
        raise ValueError('Cohort coverage changed')
    frozen = read(DESIGN / 'fingerprints.json')
    fingerprints = dict(requests_sha256=digest([[sid, arm, digest(body)] for (sid, arm), body in requests.items()]),
                        designated_sha256=digest(designated), judge_protocol_sha256=digest(judge.contract()),
                        protocol_sha256=sha(DESIGN / 'protocol.json'))
    if frozen != fingerprints:
        raise ValueError('Frozen requests, scoring or protocol changed')
    for (sid, arm), body in requests.items():
        transport.immutable(out / 'requests' / arm / f'{sid}.json', body)
    transport.immutable(out / 'freeze.json', dict(frozen, order=[list(key) for key in requests]))
    return out, requests, designated


def readout(details, designated):
    matched = {arm: {m['root_id'] for row in details[arm] for m in row['matches']} for arm in ARMS}
    targeted = {f'{sid}/{rid}' for sid, ids in designated.items() for rid in ids}
    gained, lost = matched['skill'] - matched['pure'], matched['pure'] - matched['skill']
    return dict(paired_f1=paired_f1(details['pure'], details['skill']),
                designated_hits={a: sorted(matched[a] & targeted) for a in ARMS},
                gained_roots=sorted(gained), lost_roots=sorted(lost),
                other_gained_roots=sorted(gained - targeted), other_lost_roots=sorted(lost - targeted))


def original_check(prior, sid, arm, body):
    """Follow a verified replay receipt back to the actual first model response."""
    seen = set()
    expected = None
    while prior not in seen:
        seen.add(prior)
        if read(prior/'requests'/arm/f'{sid}.json') != body:
            raise ValueError('Replayed first-check inputs differ')
        result = prior/'checks'/arm/sid/'result.json'
        if result.is_file():
            if expected is not None and sha(result) != expected:
                raise ValueError('Replayed first-check result differs')
            return prior
        receipt = read(prior/'reuse.json')
        match, = [v for v in receipt['checks'] if (v['id'],v['arm'])==(sid,arm)]
        name = receipt['prior']
        if name in ('','.','..') or Path(name).name != name:
            raise ValueError('Invalid prior study directory')
        prior = prior.parent/name
        if sha(prior/'readout.json') != receipt['prior_readout'] or expected not in (None, match['sha256']):
            raise ValueError('Replayed first-check chain differs')
        expected = match['sha256']
    raise ValueError('Cycle in prior study receipts')


def measure(results, *, endpoint, tokenizer, client, prepared=None, validator_for=None, reuse=None,
            independent_rows=None):
    """Run inside the project's server supervisor after resource and disconnect checks."""
    if endpoint not in {'http://127.0.0.1:18253/v1', 'http://127.0.0.1:18083/v1'}:
        raise ValueError('Select a registered loopback service')
    base = results / 'english_blind_verifier' / cohort.REGISTER.stem
    lock_path = base / 'protocol.lock' if prepared is None else prepared[0] / 'measure.lock'
    with checker.run_lock(lock_path):
        out, requests, designated = prepare(results) if prepared is None else prepared
        protocol = read(DESIGN / 'protocol.json')
        cfg = {name: protocol[name] for name in ('model', 'fixed_harmony_date', 'limits')}
        cfg.update(api_base=endpoint, online_reference_visible=False, freeze=read(out / 'freeze.json'))
        plan = dict(configuration=cfg, configuration_sha256=digest(cfg))
        if independent_rows is not None:
            if (digest(independent_rows) != cfg['freeze']['reference_digest']
                    or [r['id'] for r in independent_rows] != list(designated)):
                raise ValueError('Independent benchmark differs from frozen coverage')
        timeout = cfg['limits']['request_timeout_seconds']
        publication = {}
        reused = {}
        if reuse:
            if not (reuse/'readout.json').is_file() or read(reuse/'blind_judge/protocol.json') != judge.contract():
                raise ValueError('Prior paired check is unfinished or used another judge')
        for (sid, arm), body in requests.items():
            folder = out / 'checks' / arm / sid
            validator = validator_for(body) if validator_for else checker.validate_diagnostics
            if reuse and read(reuse/'requests'/arm/f'{sid}.json') == body:
                actual = original_check(reuse,sid,arm,body)
                old_cfg = dict(cfg, freeze=read(actual/'freeze.json'))
                old_plan = dict(configuration=old_cfg, configuration_sha256=digest(old_cfg))
                folder = actual/'checks'/arm/sid
                saved = transport.saved_request(folder, body['messages'], body['max_tokens'], validator,
                                                old_plan, available=timeout)
                reused[sid,arm] = sha(folder/'result.json')
            else:
                saved = transport.request_once(out, folder, body['messages'], body['max_tokens'],
                                               validator, plan, tokenizer, client, available=timeout)
            if read(folder / 'request.json')['request'] != body:
                raise ValueError(f'Actual checker input changed: {sid} {arm}')
            failed = saved['status'] == 'content_failure'
            publication[sid, arm] = dict(diagnostics=[] if failed else saved['value'], failed=failed,
                                         status=saved['status'], sha256=sha(folder / 'result.json'))
        transport.immutable(out / 'published_checks.json', [
            dict(id=sid, arm=arm, **result) for (sid, arm), result in publication.items()])
        bench = independent_rows
        if bench is None:
            bench, _ = cohort.benchmark(results / 'aligned_old99/evaluation')
        by_id = {row['id']: row for row in bench}
        rows = [by_id[sid] for sid in designated]
        coverage = dict(evaluated_questions=len(rows), evaluated_active_roots=sum(len(r['gt']) for r in rows))
        source = dict(arms=list(ARMS), freeze_sha256=sha(out / 'freeze.json'),
                      checks_sha256=sha(out / 'published_checks.json'))
        scores = out / 'scoring'
        data = (rows, publication, coverage, source)
        if reuse:
            _, _, jobs = judge.bind(scores, data, out/'blind_judge')
            cached = []
            for key in jobs:
                original = reuse/'blind_judge/judgments'/key
                if (original/'result.json').is_file():
                    link = out/'blind_judge/judgments'/key
                    if not link.exists():
                        link.parent.mkdir(parents=True,exist_ok=True)
                        link.symlink_to(os.path.relpath(original,link.parent),target_is_directory=True)
                    if link.resolve() != original.resolve():
                        raise ValueError('Different prior blind decision for the same input')
                    cached.append(key)
            transport.immutable(out/'reuse.json',dict(prior=reuse.name, prior_readout=sha(reuse/'readout.json'),
                    checks=[dict(id=sid,arm=arm,sha256=v) for (sid,arm),v in reused.items()], blind_jobs=sorted(cached)))
        first = judge.evaluate(scores, data, out / 'blind_judge',
                               endpoint=endpoint, client=client, tokenizer=tokenizer)
        result = assess(first)
        if result['formal_metrics_released']:
            result.update(readout(read(scores / 'details.json'), designated))
        transport.immutable(out / 'readout.json', result)
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=cohort.PROJECT / 'results/qwen30b_step_verifier')
    print(prepare(parser.parse_args().results)[0])
