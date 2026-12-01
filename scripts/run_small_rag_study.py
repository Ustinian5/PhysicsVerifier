"""Construct and compare two independently searchable RAG libraries for ten erroneous submissions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

from scripts import paired_rag_study as prior
from scripts import run_reference_rag_priority as isolation
from scripts import serve_small_rag_authors as transport

t, pilot, merge = prior.t, prior.pilot, prior.merge
read, write, sha, digest, require = prior.read, prior.write, prior.sha, prior.digest, prior.require
OUT = transport.MASTER
SPEC = Path(__file__).resolve().parents[1] / 'experiments/expert_rag_small_library.json'
STEP = merge.trial.STEP
READERS = merge.OUT / 'replication'
OUTLINES = STEP / 'replication'
ARMS = ('production', 'expert')
CODE = (*prior.CODE, Path(__file__), Path(transport.__file__), Path(isolation.__file__),
        Path(transport.workers.__file__), Path(transport.bridge.__file__), SPEC)


def question_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def get_screens():
    scope = read(prior.SOURCE / 'build_scope.json')
    external = isolation.hipho_holdout(scope)
    audit = isolation.workflow.materials.isolation.Audit
    generic = {(entry['source_id'], target) for entry in external['candidate_review']['decisions']
               if entry['cohort'] == 'current_build_2000'
               and entry['decision'] == 'no_same_question_evidence_generic_lexical_match'
               for target in entry['heldout_ids']}
    return audit(scope['heldout']), audit(external['question_references']), generic


def screen(screens, sid, record, review=None):
    inside, outside, generic = screens
    pending = inside.matches(record) + [e for e in outside.matches(record) if (sid, e['heldout_id']) not in generic]
    if review is not None:
        pending.extend(outside.matches(dict(record, question='', context='', answer='', prediction=review)))
    return pending


def historical_request(row, config, taxonomy):
    evidence = read(prior.SOURCE / 'experiences' / (row['id'] + '.json'))
    prior.extraction.verify_review_delivery(prior.SOURCE, row, evidence)
    first = read(prior.SOURCE / evidence['evidence'][0]['file'])['request']
    payload = dict(sample=row, taxonomy=taxonomy, max_rules_per_sample=config['max_rules_per_sample'])
    messages = prior.extraction.request_messages('extract_experience', payload, config)
    require(messages == first['messages'] and config['reasoning_effort'] == first['reasoning_effort'] == 'medium'
            and config['max_tokens'] == first['max_tokens'], 'Historical model input changed')
    return payload, messages, evidence


def prepare():
    spec = read(SPEC)
    targets = [v['id'] for v in spec['targets']]
    sources = spec['historical_sources']
    require(len(targets) == len(set(targets)) == 10 and len(sources) == len({h['id'] for h in sources})
            == len({h['family'] for h in sources}) == 60, 'Ten targets and sixty distinct historical families required')
    require(all(h['related_targets'] and set(h['related_targets']) <= set(targets) and h['shared_operation'].strip()
                for h in sources), 'Missing public mechanism review')
    frozen, _ = t.old.originals()
    earlier = read(prior.PARENT / 'public.json')
    public = read(STEP / 'public.json')
    outlines = read(OUTLINES / 'checkpoints.json')
    for target in spec['targets']:
        sid = target['id']
        require(sid not in earlier and bool(frozen[sid]['gt']) and sid in outlines and
                question_hash(public[sid]['question']) == target['public_question_sha256'],
                'Ineligible target or public statement changed')
    cases = {s: dict(public[s], checkpoints=outlines[s]['output'].get('checkpoints', []),
                     queries=outlines[s]['output'].get('queries', [])) for s in targets}
    write(OUT / 'public.json', cases)
    corp = t.historical.corpus()
    families = t.audit.families()[1]
    config = read(prior.SOURCE / 'plan.json')['configuration']
    taxonomy = read(prior.SOURCE / 'taxonomy.json')
    screens = get_screens()
    entries, allowlist, receipts = {}, {}, {}
    for h in sources:
        sid = h['id']
        row = corp[sid]
        require(question_hash(row['question']) == h['public_question_sha256'] and families[sid] == h['family'],
                'Historical source identity changed')
        record = dict(id=sid, question=row['question'], context=row['context'], answer='', prediction=row['prediction'])
        require(not t.p.SENSITIVE.search(t.wire.compact(row)) and not screen(screens, sid, record),
                'Ineligible historical source ' + sid)
        _, messages, evidence = historical_request(row, config, taxonomy)
        body = prior.api_request(messages, config)
        write(OUT / 'first_requests' / (sid + '.json'), body)
        allowlist[sid] = digest(messages)
        receipts[sid] = sha(prior.SOURCE / 'experiences' / (sid + '.json'))
        value = evidence['value']
        entries[sid] = dict(audit=value['semantic_audit'] if value else None,
                            status=value['semantic_audit']['status'] if value else 'invalid',
                            first_request=digest(body), raw=evidence['evidence'])
    write(OUT / 'reviews' / 'production.json', entries)
    files = [prior.SOURCE / n for n in ('plan.json','taxonomy.json','reference_delivery.json','build_scope.json')]
    files += [STEP/'public.json', OUTLINES/'checkpoints.json', OUTLINES/'decisions.json',
              READERS/'publication.json', READERS/'details.json', OUT/'reviews/production.json']
    write(OUT/'plan.json', dict(code={p.name:sha(p) for p in CODE}, public=sha(OUT/'public.json'),
          inputs={str(p):sha(p) for p in files}, sources=receipts, targets=targets,
          judge=t.judge.contract(), expert=prior.EXPERT, human_gold=False, top_k=2,
          design='Ten erroneous targets query both complete, independently indexed libraries. Same problem-only '
                 'English queries, BM25, two full cases, protected blind readings, CHECK, merge and blind line judge. '
                 'Every historical source is reviewed independently by both authors. The public relevance map '
                 'is available only for retrieval evaluation. First-pass technical failures are reported.'))
    transport.prepare_exchange(sha(OUT/'plan.json'), allowlist)


def verify_plan():
    plan = read(OUT/'plan.json')
    require(plan['code'] == {p.name: sha(p) for p in CODE} and plan['public'] == sha(OUT/'public.json')
            and plan['judge'] == t.judge.contract() and all(sha(Path(k)) == v for k,v in plan['inputs'].items()),
            'Study implementation, source release, public inputs or scoring changed')
    return plan


def author_one(row, config, taxonomy, ask):
    sid = row['id']
    dest = OUT/'reviews/expert'/(sid+'.json')
    if dest.exists():
        saved = read(dest)
        require(saved['first_request'] == digest(read(OUT/'first_requests'/(sid+'.json'))),
                'Previously reviewed input changed')
        return saved
    payload, messages, _ = historical_request(row, config, taxonomy)
    first = read(OUT/'first_requests'/(sid+'.json'))
    audit, error, traces = None, None, []
    for attempt in range(2):
        body = prior.api_request(messages, config)
        require(attempt or body == first, 'Mismatched expert first request')
        key = digest(body)
        folder = OUT/'expert_api'/key
        write(folder/'request.json', body)
        if (folder/'response.json').is_file():
            raw = read(folder/'response.json')
        else:
            raw = ask(body)
            write(folder/'response.json', raw)
        traces.append(dict(request=key, response=digest(raw)))
        if raw.get('transport_status') == 'no_terminal_response':
            require(raw['request'] == key and raw['journal_sha256'], 'Unbound expert failure')
            error = 'transport_incomplete'
            break
        require(raw['model'] == prior.EXPERT and raw['reasoning']['effort'] == 'medium' and raw.get('id'),
                'Unexpected expert identity')
        if raw['status'] == 'incomplete' and (raw.get('incomplete_details') or {}).get('reason') == 'max_output_tokens':
            error = 'output_limit'
            break
        require(raw['status'] == 'completed', 'Expert request failed')
        text = prior.final_text(raw)
        if t.p.SENSITIVE.search(text):
            error = 'ineligible_output'
            break
        if text.startswith('```json\n') and text.endswith('```'):
            text = text[8:-3].strip()
        draft = {'_unparsed_response_text':text}
        try:
            escaped, _ = prior.extraction.old.escape_json_controls(text)
            draft, _, _ = prior.extraction.old.b.parse_json_escapes(escaped, repair=True)
            value = prior.extraction.old.extraction.normalize_120b_experience(draft, **payload, legacy_symbolic=False)
            audit = prior.extraction.review_fields.without_rule_metadata(value)['semantic_audit']
            break
        except (KeyError, TypeError, ValueError) as exc:
            if attempt:
                error = 'invalid'
                break
            messages = prior.extraction.request_messages('repair_experience',
                dict(original=payload, draft=draft, validation_error=str(exc)), config)
    result = dict(first_request=digest(first), status=audit['status'] if audit else error, audit=audit, traces=traces)
    write(dest, result)
    return result


def author(attempt):
    plan = verify_plan()
    rows = t.historical.corpus()
    config = read(prior.SOURCE/'plan.json')['configuration']
    taxonomy = read(prior.SOURCE/'taxonomy.json')
    work = OUT/'author_handoff'/f'attempt-{attempt}'
    work.mkdir(parents=True, exist_ok=True)
    exchange = transport.bridge.Exchange(work.parent, attempt)
    require(exchange.design == sha(OUT/'plan.json'), 'Author handoff belongs to another study')
    with t.p.final.base.r.run_lock(work.parent/'active.lock'), transport.exchange_paths():
        t.p.final.base.runtime.wait_detached(work, exchange.design)
        try:
            def review(sid):
                return author_one(rows[sid], config, taxonomy, lambda body: transport.ask_author(exchange, body))
            with ThreadPoolExecutor(max_workers=3) as pool:
                ids = list(plan['sources'])
                reviews = dict(zip(ids, pool.map(review, ids)))
            write(OUT/'reviews/expert.json', reviews)
        finally:
            exchange.put(exchange.terminal(transport.REQUESTS), dict(state='closed'))


def case_documents(reviews, rows, policy, screens):
    docs = []
    for sid, item in sorted(reviews.items()):
        audit = item['audit']
        if audit is None or (policy == 'errors' and audit['status'] != 'error_found'):
            continue
        require(item['status'] == audit['status'] and item['status'] in
                ('error_found','no_error_found','uncertain'), 'Invalid review status')
        row = rows[sid]
        review = json.dumps(audit, ensure_ascii=False)
        note = (prior.en.QUESTION + row['question'] + prior.en.ANSWER + row['prediction'] +
                '\n\nHistorical review\n' + review)
        title = ' '.join(row['question'].split())[:160]
        visible = dict(id=sid, question='', context='', answer='', prediction=title+'\n'+note)
        require(not t.p.SENSITIVE.search(note) and not screen(screens, sid, visible, review),
                'Historical article needs isolation review: ' + sid)
        docs.append(t.document(sid, title, note))
    return docs


def retrieve(documents, public):
    # The search interface receives articles and queries only. Relevance annotations are held by the scorer.
    index = t.FlatMemory(documents)
    routes = {}
    for sid, row in public.items():
        phrases = [x for x in row['queries'] if re.search('[A-Za-z]', x) and not re.search('[\u3400-\u9fff]', x)]
        query = ' '.join(phrases) or row['question']
        ranked = index.search(query, 2)
        routes[sid] = dict(query=query, fallback=not phrases,
                           hits=[dict(id=h['id'], score=h['score']) for h in ranked])
    return routes


def prepare_bank(arm):
    plan = verify_plan()
    policy = read(OUT/'admission.json')
    require(policy['plan'] == sha(OUT/'plan.json') and policy['admit'] in ('all_valid','errors'),
            'Unregistered inclusion policy')
    reviews = read(OUT/'reviews'/(arm+'.json'))
    require(set(reviews) == set(plan['sources']), 'Not all sixty historical reviews were accounted for')
    rows = t.historical.corpus()
    docs = case_documents(reviews, rows, policy['admit'], get_screens())
    routes = retrieve(docs, read(OUT/'public.json'))
    folder = OUT/'banks'/arm
    write(folder/'cases.json', docs)
    write(folder/'routes.json', routes)
    write(folder/'receipt.json', dict(cases=sha(folder/'cases.json'), routes=sha(folder/'routes.json'),
          reviews=sha(OUT/'reviews'/(arm+'.json')), reviewed=len(reviews), admitted=len(docs),
          statuses=dict(Counter(v['status'] for v in reviews.values())), admission=sha(OUT/'admission.json')))
    return {d['id']: d['text'] for d in docs}, routes


def packet(row, notes):
    return dict(problem=row['question'], public_context=row['context'],
                numbered_student_solution=list(enumerate(row['prediction'].splitlines(), 1)),
                previous_findings=row['earlier'], independent_checkpoints=row['checkpoints'], historical_notes=notes)


def generate(ctx, arms):
    public = read(OUT/'public.json')
    readers = read(READERS/'publication.json')
    previous = read(OUTLINES/'publication.json')['questions']
    banks = {arm: prepare_bank(arm) for arm in arms}
    for sid in verify_plan()['targets']:
        row = public[sid]
        base = readers[sid]['arms']['two_blind']
        blank = t.wire.make_body(t.method.CHECK, packet(row, []), t.method.CHECK_SCHEMA, t.BUDGET['check'])
        require(digest(blank) == previous[sid]['empty']['call'], 'Archived empty control differs from this CHECK')
        for arm in sorted(arms, key=lambda a: digest([sid,a])):
            articles, routes = banks[arm]
            sources = [h['id'] for h in routes[sid]['hits']]
            notes = [articles[k] for k in sources]
            call = t.emit(OUT, 'check', packet(row, notes), t.method.CHECK, t.method.CHECK_SCHEMA, ctx)
            additions, rejected = t.method.publish(call['output'], row['prediction'])
            kept, trace = merge.select(OUT, row['question'], base, additions, ctx)
            actual = read(OUT/'check/items'/call['key']/'request.json')
            content = json.loads(actual['messages'][1]['content'])
            require(content.pop('historical_notes') == notes, 'Retrieved articles were not delivered in full')
            content['historical_notes'] = []
            expected = json.loads(blank['messages'][1]['content'])
            require(content == expected and actual['messages'][0] == blank['messages'][0] and
                    {k:v for k,v in actual.items() if k!='messages'} == {k:v for k,v in blank.items() if k!='messages'},
                    'Input outside the historical material changed')
            write(OUT/'checks_by_arm'/arm/(sid+'.json'), dict(sources=sources, case_hashes=list(map(digest, notes)),
                  check=call['key'], state=call['status'], rejected=rejected, merge=trace, diagnoses=base+kept))


def score(ctx):
    spec = read(SPEC)
    ids = [v['id'] for v in spec['targets']]
    publication = {sid:{a:read(OUT/'checks_by_arm'/a/(sid+'.json')) for a in ARMS} for sid in ids}
    write(OUT/'publication.json', publication)
    relevance = {sid:{r['id'] for r in spec['historical_sources'] if sid in r['related_targets']} for sid in ids}
    retrieval = {}
    for arm in ARMS:
        docs = {r['id'] for r in read(OUT/'banks'/arm/'cases.json')}
        items = {}
        for sid in ids:
            picked = publication[sid][arm]['sources']
            items[sid] = dict(selected=picked, eligible_relevant=len(relevance[sid] & docs),
                              related_selected=[s for s in picked if s in relevance[sid]])
        retrieval[arm] = dict(library_size=len(docs), questions_with_related=sum(bool(v['related_selected']) for v in items.values()),
                              related_articles=sum(len(v['related_selected']) for v in items.values()),
                              delivered_articles=sum(len(v['selected']) for v in items.values()), by_question=items)
    write(OUT/'retrieval.json', retrieval)
    with patch.multiple(pilot, OUT=OUT, DEV=OUTLINES, CAL=READERS, ARMS=ARMS):
        pilot.score(ctx)
    details = read(OUT/'details.json')
    archived = read(READERS/'details.json')['arms']
    def ordered(rows):
        by_id = {r['id']:r for r in rows}
        return [by_id[sid] for sid in ids]
    def roots(rows):
        return {(r['id'],m['root_id']) for r in rows for m in r['matches']}
    aligned = {a:ordered(details[a]) for a in ARMS}
    aligned.update({a:ordered(archived[a]) for a in ('empty','pure')})
    comparisons = {}
    for new, old in [('expert','production'),('expert','empty'),('production','empty')]:
        left, right = aligned[old], aligned[new]
        changes = [b['hits']-a['hits'] for a,b in zip(left,right)]
        comparisons[new+'_vs_'+old] = dict(prior.paired.paired_f1(left,right),
            improved=sum(x>0 for x in changes), tied=changes.count(0), worsened=sum(x<0 for x in changes),
            gained=[list(x) for x in sorted(roots(right)-roots(left))],
            lost=[list(x) for x in sorted(roots(left)-roots(right))])
    measured = read(OUT/'results.json')['scores']
    write(OUT/'readout.json', dict(study=sha(OUT/'plan.json'), admission=sha(OUT/'admission.json'),
          bench='ten deliberately selected erroneous step-level submissions', scores=measured,
          controls={a:t.old.step.judge.match.summarize(aligned[a]) for a in ('empty','pure')},
          paired=comparisons, receipts={a:sha(OUT/'banks'/a/'receipt.json') for a in ARMS},
          retrieval=sha(OUT/'retrieval.json'),
          judge_pass={a:measured[a]['first_pass']['technical_failure_rate'] <= .05 for a in ARMS}))


def run_checks(arm, offline):
    from transformers import AutoTokenizer
    verify_plan()
    arms = ARMS if arm == 'both' else (arm,)
    with ExitStack() as stack:
        stack.enter_context(patch.object(t, 'OUT', OUT))
        stack.enter_context(patch.object(t.wire, 'DATE', t.node.CHECK_DATE))
        if offline:
            ctx = SimpleNamespace(url='', client=None, tokenizer=AutoTokenizer.from_pretrained(
                t.node.host.HOT/'models/gpt-oss-120b', local_files_only=True))
        else:
            stack.enter_context(patch.object(merge.trial, 'TRIAL_FILES', CODE))
            ctx, start = stack.enter_context(merge.trial.runtime(OUT, (7,6,5,4), t.judge.PORT))
        def work():
            generate(ctx, arms)
            if arm == 'both':
                score(ctx)
        try:
            work()
        except t.wire.MissingResponse:
            if offline:
                raise
            start()
            work()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('prepare','admit','author','confirm-author','bank','run','confirm','verify'))
    cli.add_argument('--attempt', type=int, default=1)
    cli.add_argument('--admission', choices=('all_valid','errors'))
    cli.add_argument('--arm', choices=(*ARMS,'both'), default='both')
    args = cli.parse_args()
    t.node.node()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'admit':
        require(args.admission is not None, 'Explicit historical inclusion policy required')
        verify_plan()
        write(OUT/'admission.json', dict(plan=sha(OUT/'plan.json'), admit=args.admission))
    elif args.action == 'author':
        author(args.attempt)
    elif args.action in ('confirm','confirm-author'):
        folder = OUT if args.action == 'confirm' else OUT/'author_handoff'/f'attempt-{args.attempt}'
        t.p.final.confirm(folder, sha(OUT/'plan.json'))
    elif args.action == 'bank':
        for arm in ARMS if args.arm == 'both' else (args.arm,):
            prepare_bank(arm)
    else:
        run_checks(args.arm, args.action == 'verify')


if __name__ == '__main__':
    main()
