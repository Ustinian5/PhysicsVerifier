"""Test physically reviewed, directly assigned historical audits on the frozen erroneous papers."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_small_rag_study as study

t, pilot = study.t, study.pilot
read, freeze, sha, digest, require = study.read, t.p.final.immutable, study.sha, study.digest, study.require
SPEC = study.SPEC.with_name('verified_case_delivery.json')
OUT = study.OUT / 'verified_delivery'
CODE = (*study.CODE, Path(__file__), SPEC)
ARMS = study.ARMS


def visible_review(audit):
    fields = ('line_start', 'line_end', 'message', 'correction')
    return dict(status=audit['status'], summary=audit['summary'],
                key_errors=[{k: e[k] for k in fields} for e in audit['key_errors']],
                uncertain=audit['uncertain'])


def documents(source, row, card, reviews, screens):
    first = read(study.OUT / 'first_requests' / (source + '.json'))
    require(all(v['first_request'] == digest(first) for v in reviews.values()), 'Historical inputs differ')
    require(card['expert_review_sha256'] == digest(reviews['expert']['audit']), 'Different expert draft')
    payload = json.loads(first['input'][0]['content'])
    lines = payload['prediction_lines']
    original = row['prediction'].splitlines()
    require(payload['question'] == row['question'] and
            [v['text'].rstrip('\r\n') for v in lines] == original,
            'Historical text does not match the author request')
    for a, b in card['verified_lines']:
        require(1 <= a <= b <= len(lines) and any(l['text'].strip() for l in lines[a-1:b]),
                'Physical verification has no source passage')
    numbered = '\n'.join(f"L{i} {line}" for i,line in enumerate(original, 1))
    cases = {}
    for arm, rec in reviews.items():
        if arm == 'expert' and 'amendment' in card:
            review = card['amendment']
            require(review == visible_review(review), 'Invalid expert amendment')
        else:
            review = visible_review(rec['audit'])
        for item in review['key_errors']:
            require(1 <= item['line_start'] <= item['line_end'] <= len(lines), 'Invalid historical finding')
        text = (study.prior.en.QUESTION + row['question'] + study.prior.en.ANSWER + numbered +
                '\n\nHistorical review\n' + json.dumps(review, ensure_ascii=False, sort_keys=True))
        check = dict(id=source, question='', context='', answer='', prediction=text)
        require(not t.p.SENSITIVE.search(text) and not study.screen(screens, source, check,
                json.dumps(review, ensure_ascii=False)), 'Historical packet failed isolation')
        cases[arm] = text
    return cases


def historical_reviews(upstream, spec):
    production = read(study.OUT/'reviews/production.json')
    expert, origins, raw_files = {}, {}, {}
    for source in upstream['sources']:
        path = study.OUT/'reviews/expert'/(source+'.json')
        if path.is_file():
            require(source not in spec['codex_reviews'], 'Two expert records for one source')
            item = read(path)
            raw_files[str(path)] = sha(path)
            for tr in item['traces']:
                folder = study.OUT/'expert_api'/tr['request']
                resp = read(folder/'response.json')
                require(digest(read(folder/'request.json')) == tr['request'] and digest(resp) == tr['response']
                        and resp['model'] == study.prior.EXPERT and resp['reasoning']['effort'] == 'medium',
                        'API provenance differs')
            origins[source] = 'astra_api'
        else:
            item = spec['codex_reviews'][source]
            require(item['audit'] == visible_review(item['audit']), 'Invalid source-only Codex review')
            origins[source] = 'codex'
        require(item['first_request'] == production[source]['first_request'] and
                item['status'] == item['audit']['status'], 'Expert input or status differs')
        expert[source] = item
    require(set(production) == set(expert) and set(spec['codex_reviews']) ==
            {s for s, author in origins.items() if author == 'codex'}, 'Incomplete historical review accounting')
    reviews = dict(production=production, expert=expert)
    freeze(OUT/'authorship.json', dict(origins=origins, api_files=raw_files,
           statuses={a:dict(Counter(v['status'] for v in group.values())) for a,group in reviews.items()}))
    return reviews


def prepare():
    upstream = study.verify_plan()
    spec = read(SPEC)
    routes = spec['routes']
    cards = spec['sources']
    targets = upstream['targets']
    require(set(targets) == set(routes) and set(cards) == {k for route in routes.values() for k in route} and
            all(len(route) == len(set(route)) for route in routes.values()), 'Incomplete delivery map')
    historical = read(study.SPEC)['historical_sources']
    eligible = {r['id']:r for r in historical}
    require(all(sid in eligible[k]['related_targets'] for sid, route in routes.items() for k in route),
            'Source without registered public physics link')
    all_reviews = historical_reviews(upstream, spec)
    corpus = t.historical.corpus()
    screens = study.get_screens()
    banks = {a:{} for a in ARMS}
    for source, card in cards.items():
        reviews = {a:all_reviews[a][source] for a in ARMS}
        require(card['verification'].strip() and all(r['audit'] for r in reviews.values()), 'Unreviewed source')
        for arm, text in documents(source, corpus[source], card, reviews, screens).items():
            banks[arm][source] = text
    public = read(study.OUT/'public.json')
    freeze(OUT/'public.json', public)
    freeze(OUT/'banks.json', banks)
    freeze(OUT/'retrieval.json', dict(method='fixed physical pairing, direct full delivery', routes=routes,
          covered=sum(bool(v) for v in routes.values()), delivered_per_arm=sum(map(len, routes.values()))))
    previous = read(study.OUTLINES/'publication.json')['questions']
    controls = {}
    for sid in targets:
        blank = t.wire.make_body(t.method.CHECK, study.packet(public[sid], []), t.method.CHECK_SCHEMA, t.BUDGET['check'])
        require(digest(blank) == previous[sid]['empty']['call'], 'Different empty CHECK')
        controls[sid] = digest(blank)
    inputs = [study.OUT/'plan.json', study.OUT/'reviews/production.json', OUT/'authorship.json',
              study.READERS/'publication.json', study.READERS/'details.json', study.OUTLINES/'decisions.json']
    freeze(OUT/'plan.json', dict(code={p.name:sha(p) for p in CODE}, public=sha(OUT/'public.json'),
           banks=sha(OUT/'banks.json'), routes=sha(OUT/'retrieval.json'), inputs={str(p):sha(p) for p in inputs},
           targets=targets, controls=controls, judge=t.judge.contract(), model=t.wire.MODEL,
           design=spec['design'], human_gold=False))


def verify():
    plan = read(OUT/'plan.json')
    require(plan['code'] == {p.name:sha(p) for p in CODE} and plan['public'] == sha(OUT/'public.json') and
            plan['banks'] == sha(OUT/'banks.json') and plan['routes'] == sha(OUT/'retrieval.json') and
            plan['judge'] == t.judge.contract() and all(sha(Path(k)) == v for k,v in plan['inputs'].items()),
            'Frozen study changed')
    return plan


def generate(ctx, plan):
    banks, routes = read(OUT/'banks.json'), read(OUT/'retrieval.json')['routes']
    public, readers = read(OUT/'public.json'), read(study.READERS/'publication.json')
    archived = read(study.OUTLINES/'publication.json')['questions']

    def run_question(sid):
        row, base = public[sid], readers[sid]['arms']['two_blind']
        blank = t.wire.make_body(t.method.CHECK, study.packet(row, []), t.method.CHECK_SCHEMA, t.BUDGET['check'])
        require(digest(blank) == plan['controls'][sid], 'Different blind control')
        for arm in sorted(ARMS, key=lambda a: digest([sid,a])):
            sources = routes[sid]
            notes = [banks[arm][source] for source in sources]
            if notes:
                call = t.emit(OUT, 'check', study.packet(row, notes), t.method.CHECK, t.method.CHECK_SCHEMA, ctx)
                additions, rejected = t.method.publish(call['output'], row['prediction'])
                kept, trace = study.merge.select(OUT, row['question'], base, additions, ctx)
                actual = read(OUT/'check/items'/call['key']/'request.json')
                payload = json.loads(actual['messages'][1]['content'])
                require(payload.pop('historical_notes') == notes, 'Incomplete historical delivery')
                payload['historical_notes'] = []
                require(payload == json.loads(blank['messages'][1]['content']) and actual['messages'][0] ==
                        blank['messages'][0] and {k:v for k,v in actual.items() if k!='messages'} ==
                        {k:v for k,v in blank.items() if k!='messages'}, 'Blind CHECK changed')
                result = dict(check=call['key'], state=call['status'], rejected=rejected, merge=trace,
                              diagnoses=base+kept)
            else:
                result = dict(check=archived[sid]['empty']['call'], state='archived_empty',
                              diagnoses=readers[sid]['arms']['empty'])
            freeze(OUT/'checks_by_arm'/arm/(sid+'.json'), dict(result, sources=sources,
                   case_hashes=[digest(n) for n in notes]))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_question, plan['targets']))
    freeze(OUT/'publication.json', {sid:{a:read(OUT/'checks_by_arm'/a/(sid+'.json')) for a in ARMS}
                                   for sid in plan['targets']})


def score(ctx, plan):
    with patch.multiple(pilot, OUT=OUT, DEV=study.OUTLINES, CAL=study.READERS, ARMS=ARMS):
        pilot.score(ctx)
    details = read(OUT/'details.json')
    archived = read(study.READERS/'details.json')['arms']
    cases = {**details, **{k:archived[k] for k in ('empty','pure')}}
    rows = {}
    for arm, values in cases.items():
        index = {r['id']:r for r in values}
        rows[arm] = [index[s] for s in plan['targets']]
    scores = read(OUT/'results.json')['scores']
    comparisons = {}
    for new, old in [('expert','empty'), ('expert','production'), ('production','empty')]:
        def hits(arm):
            return {(r['id'],m['root_id']) for r in rows[arm] for m in r['matches']}
        a,b = hits(new), hits(old)
        comparisons[new+'_vs_'+old] = dict(study.prior.paired.paired_f1(rows[old],rows[new]),
            gained=sorted(map(list,a-b)), lost=sorted(map(list,b-a)))
    freeze(OUT/'readout.json', dict(plan=sha(OUT/'plan.json'), delivery=read(OUT/'retrieval.json'),
           scores=scores, controls={a:t.old.step.judge.match.summarize(rows[a]) for a in ('empty','pure')},
           paired=comparisons, first_pass_accepted={a:scores[a]['first_pass']['technical_failure_rate'] <= .05
           for a in ARMS}, authorship=sha(OUT/'authorship.json')))


def run(offline):
    from transformers import AutoTokenizer
    plan = verify()
    with ExitStack() as stack:
        stack.enter_context(patch.object(t,'OUT',OUT))
        if offline:
            ctx = SimpleNamespace(url='', client=None, tokenizer=AutoTokenizer.from_pretrained(
                t.node.host.HOT/'models/gpt-oss-120b', local_files_only=True))
        else:
            stack.enter_context(patch.object(study.merge.trial, 'TRIAL_FILES', CODE))
            ctx,start = stack.enter_context(study.merge.trial.runtime(OUT,(7,6,5,4),t.judge.PORT))
        for stage in (generate, score):
            try:
                stage(ctx, plan)
            except t.wire.MissingResponse:
                if offline:
                    raise
                start()
                stage(ctx, plan)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('prepare','run','confirm','verify'))
    args = cli.parse_args()
    t.node.node()
    with patch.object(t.wire,'DATE',t.node.CHECK_DATE):
        if args.action == 'prepare':
            prepare()
        elif args.action == 'confirm':
            t.p.final.confirm(OUT, sha(OUT/'plan.json'))
        else:
            run(args.action == 'verify')


if __name__ == '__main__':
    main()
