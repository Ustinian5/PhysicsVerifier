"""Development probe: can a source-derived calculation help 120B use a historical principle?"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
from unittest.mock import patch

from scripts import run_gold_principle_trial as original


read, sha, digest, freeze, require = original.read, original.sha, original.digest, original.freeze, original.require
PAPER = 'trainphysics_3441'
SOURCE = '080c96200cb016d2e678a8128cf2a7013b3dccef7119aa8e90c7da400dc22b50'
OUT = original.OUT/'kepler_execution_probe'
CODE = (*original.CODE, Path(__file__))
ARMS = ('operands', 'historical_rule', 'evaluated_rule')
PAIR = re.compile(r'\bperiod of (?:about |approximately )?(?P<years>\d[\d,]*(?:\.\d+)?)\s+years?,\s*so\s*\$\s*a\s*(?:\\approx|≈|=)\s*(?P<au>\d+(?:\.\d+)?)\s*\$\s*AU\b', re.I)
ENDPOINT = ('Report whether the checker locates an inconsistency between the period and semimajor axis '
            'in each full answer. Inspect both the original and a single-number consistency control. '
            'A calculation-specific signal requires detection on the original only in the evaluated-rule arm, '
            'with no such accusation on its consistent control. An operands-only detection credits localization. '
            'A historical-rule detection with no operands-only detection credits the written relation at this location. '
            'This case was selected after an observed miss; it measures feasibility, not population F1.')


def operands(prediction):
    hits = list(PAIR.finditer(prediction))
    require(len(hits) == 1, 'Need one explicit period–semimajor-axis claim')
    hit = hits[0]
    period = float(hit['years'].replace(',', ''))
    axis = float(hit['au'])
    require(period > 0 and axis > 0, 'Expected a positive orbital period and semimajor axis')
    return hit, dict(student_excerpt=hit[0], period_earth_years=period, semimajor_axis_au=axis)


def papers(row):
    require('Sun' in row['question'] and 'astronomical units' in row['question'] and 'Earth' in row['question'],
            'Heliocentric astronomical-unit conversion is conditional on this setting')
    original_text = row['prediction']
    hit, numbers = operands(original_text)
    self_consistent_years = round(numbers['semimajor_axis_au']**1.5)
    start, end = hit.span('years')
    replacement = format(self_consistent_years, ',d')
    changed = original_text[:start] + replacement + original_text[end:]
    require(changed != original_text and operands(changed)[1]['semimajor_axis_au'] == numbers['semimajor_axis_au'],
            'The consistency control must differ only in the displayed period')
    return dict(original=row, consistent=dict(row, prediction=changed))


def messages(row, arm, card):
    _, numbers = operands(row['prediction'])
    user = dict(public_quantities_from_student=numbers)
    if arm != 'operands':
        user['reference_principle'] = card
    if arm == 'evaluated_rule':
        # For a heliocentric Newtonian orbit, solar μ is 4π² to the stated precision in AU³/year².
        value = numbers['semimajor_axis_au']**3/numbers['period_earth_years']**2
        user['calculation_from_reference'] = dict(expression='(a / AU)^3 / (T / Earth year)^2',
                                                  value=round(value, 8))
    user['target_submission'] = {k:row[k] for k in ('question', 'context', 'prediction')}
    return [dict(role='system', content=original.PROMPT),
            dict(role='user', content=json.dumps(user, ensure_ascii=False).replace('<|', '\\u003c|'))]


def prepare():
    source = original.OUT
    assignment = read(source/'assigned.json')['selections'][PAPER]
    require(assignment['source'] == SOURCE and read(source/'verification.json')['offline_replay'],
            'Unverified source or paper')
    card = read(source/'principles.json')[PAPER]
    require(card == {k:assignment[k] for k in ('conditions', 'check')}, 'Historical rule changed')
    dataset = papers(read(source/'public.json')[PAPER])
    freeze(OUT/'public.json', dataset)
    tok = original.tokenizer()
    cfg = read(original.old.PURE/'plan.json')['configuration']
    budgets = {}
    for name, row in dataset.items():
        for arm in ARMS:
            msg = messages(row, arm, card)
            encoded = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, reasoning_effort='medium')
            original.cross.en.verify_visible_users(encoded, msg)
            count = len(tok.encode(encoded, add_special_tokens=False))
            require(count + cfg['limits']['max_tokens_per_response'] <= cfg['limits']['context_window'], 'Input exceeds window')
            budgets[f'{name}/{arm}'] = dict(tokens=count, messages=digest(msg))
    freeze(OUT/'plan.json', dict(code={f.name:sha(f) for f in CODE}, public=sha(OUT/'public.json'),
           base=sha(original.old.PURE/'plan.json'), source=SOURCE, card=card, prompts=budgets, endpoint=ENDPOINT,
           source_registration=sha(source/'assigned.json'), human_gold=False))


def run(online):
    plan = read(OUT/'plan.json')
    require(plan['code'] == {f.name:sha(f) for f in CODE} and plan['public'] == sha(OUT/'public.json')
            and plan['base'] == sha(original.old.PURE/'plan.json')
            and plan['source_registration'] == sha(original.OUT/'assigned.json'), 'Frozen probe changed')
    dataset = read(OUT/'public.json')
    cfg = read(original.old.PURE/'plan.json')['configuration']
    cfg = dict(cfg, model=cfg['model']['model'], api_base=original.cross.ENDPOINT)
    opts = dict(configuration=cfg, configuration_sha256=digest(cfg))
    token_limit = cfg['limits']['max_tokens_per_response']
    timeout = cfg['limits']['request_timeout_seconds']
    result = {}
    with ExitStack() as stack:
        client = None
        if online:
            stack.enter_context(patch.object(original.study.merge.trial, 'TRIAL_FILES', CODE))
            ctx, start = stack.enter_context(original.study.merge.trial.runtime(OUT, (4, 6, 5, 7), original.old.PORT))
            if not (OUT/'publication.json').is_file():
                start()
            tokenizer, client = ctx.tokenizer, ctx.client
        else:
            tokenizer = original.tokenizer()
        for key in sorted(plan['prompts'], key=lambda k:digest(['kepler_probe', k])):
            name, arm = key.split('/')
            target = dataset[name]
            msg = messages(target, arm, plan['card'])
            path = OUT/'checks'/key
            require(digest(msg) == plan['prompts'][key]['messages'], 'Unexpected visible messages')
            args = (path, msg, token_limit, original.old.validate, opts)
            if (path/'result.json').is_file():
                answer = original.judge.transport.saved_request(*args, available=timeout)
            else:
                require(online, 'Missing real response in offline replay')
                answer = original.judge.transport.request_once(OUT, *args, tokenizer, client, available=timeout)
            raw = read(path/'raw.json')
            actual = tokenizer.decode(raw['prompt_token_ids'], skip_special_tokens=False)
            original.judge.transport.validate_effective_input(raw, tokenizer, cfg['fixed_harmony_date'])
            original.cross.en.verify_visible_users(actual, msg)
            req = read(path/'request.json')['request']
            require(original.PROMPT in actual and req['messages']==msg and req['model']==cfg['model'] and
                    req['max_tokens']==token_limit and req['temperature']==0 and req['top_p']==1 and
                    req['reasoning_effort']=='medium', 'Actual inference differs from the frozen comparison')
            result[key] = dict(status=answer['status'], reason=answer['reason'], diagnostics=answer['value'] or [],
                               request=sha(path/'request.json'), raw=sha(path/'raw.json'))
            print(key, result[key]['status'], flush=True)
        freeze(OUT/'publication.json', result)
    if not online:
        release_path = max(OUT.glob('service_run_*/release.json'), key=lambda f:int(f.parent.name.rsplit('_', 1)[1]))
        release = read(release_path)
        require(release['gauges'] and not any(release['gauges'].values()) and not release['owned_gpu_pids']
                and not release['session_workers'] and not release['port_listeners'], 'Incomplete GPU release')
        freeze(OUT/'verification.json', dict(node='node14', gpu=read(release_path.parent/'deployment.json')['gpu_index'],
               released_unix=release['unix'], release=sha(release_path), plan=sha(OUT/'plan.json'),
               publication=sha(OUT/'publication.json'), offline_replay=True))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('prepare', 'confirm', 'run', 'verify'))
    action = cli.parse_args().action
    if action == 'prepare':
        prepare()
    elif action == 'confirm':
        original.study.t.p.final.confirm(OUT, sha(OUT/'plan.json'))
    else:
        run(action == 'run')
