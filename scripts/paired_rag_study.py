"""Compare two authors of a production RAG case, with one complete case per blind check."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from rule_framework import verifier_english as en
from scripts import pilot_expert_rag as pilot
from scripts import run_corrected_extraction as extraction
from scripts import score_step_exam_reference as paired

t, merge = pilot.t, pilot.merge
read, write, require, sha, digest = pilot.read, pilot.write, pilot.require, pilot.sha, pilot.digest
PARENT, CONF = pilot.PARENT, pilot.PARENT/'confirmation'
SOURCE = t.historical.SOURCE
OUT = PARENT.parent/'expert_rag_paired'
EXPERT = 'gpt-6.2-astra'
ARMS = ('production', 'expert')
WORKER = Path(__file__).with_name('run_paired_rag_workers.py')
CODE = (*pilot.CODE, Path(__file__), WORKER, Path(extraction.__file__), Path(en.__file__),
        Path(extraction.old.extraction.__file__), Path(extraction.old.__file__),
        Path(extraction.review_fields.__file__), Path(paired.__file__))


def freeze():
    t.node.node()
    old = read(PARENT/'plan.json')
    for key in ('public','cohorts','catalog'):
        require(sha(PARENT/(key+'.json')) == old[key], 'Frozen '+key+' changed')
    cohorts = read(PARENT/'cohorts.json')['splits']
    targets = cohorts['confirmation']
    require(len(targets) == len({r['family'] for r in targets}) == 36 and
            not {r['family'] for r in targets} & {r['family'] for r in cohorts['development']},
            'Confirmation families changed')
    cases = SOURCE.parent/'libraries/cases.json'
    catalog = read(PARENT/'catalog.json')
    require(sha(cases) == old['source_cases_sha256'] and len(catalog) == 982, 'Construction release changed')
    corpus = t.historical.corpus()
    public, outlines = read(PARENT/'public.json'), read(CONF/'checkpoints.json')
    memory = t.FlatMemory([t.document(s, corpus[s]['question'][:160], corpus[s]['question']) for s in catalog])
    queries, routes, eligible = {}, {}, set(catalog)
    for r in targets:
        sid = r['id']
        words = outlines[sid]['output'].get('queries', [])
        queries[sid] = ' '.join([public[sid]['question'], *words])
        routes[sid] = []
    # Allocate reserves before any expert response. A historical family can serve just one target.
    for _ in range(6):
        for sid in routes:
            hits = memory.search(queries[sid], 1, eligible)
            if hits:
                source = hits[0]['id']
                family = catalog[source]['family']
                routes[sid].append(dict(source=source, family=family, lexical_score=hits[0]['score']))
                eligible.difference_update([k for k in eligible if catalog[k]['family']==family])
    require(all(routes.values()), 'No historical candidate for a target')
    allowed = {}
    for candidates in routes.values():
        for candidate in candidates:
            source = candidate['source']
            evidence = read(SOURCE/'experiences'/(source+'.json'))['evidence'][0]
            path = SOURCE/evidence['file']
            require(sha(path)==evidence['sha256'], 'First historical request drift')
            messages = read(path)['request']['messages']
            if not t.p.SENSITIVE.search(t.wire.compact(messages)):
                allowed[source] = digest(messages)
    write(OUT/'author_allowlist.json', allowed)
    write(OUT/'routes.json', routes)
    write(OUT/'public.json', {s: dict(public[s], checkpoints=outlines[s]['output'].get('checkpoints', []))
                              for s in routes})
    inputs = [PARENT/'plan.json', PARENT/'public.json', PARENT/'catalog.json', PARENT/'cohorts.json',
              CONF/'checkpoints.json', CONF/'decisions.json', pilot.CAL/'publication.json',
              pilot.CAL/'details.json', SOURCE/'plan.json', SOURCE/'taxonomy.json',
              SOURCE/'reference_delivery.json', cases]
    write(OUT/'plan.json', dict(public=sha(OUT/'public.json'), routes=sha(OUT/'routes.json'),
        code={p.name:sha(p) for p in CODE}, inputs={str(p):sha(p) for p in inputs},
        judge=t.judge.contract(), allowlist=sha(OUT/'author_allowlist.json'), arms=list(ARMS), targets=[r['id'] for r in targets],
        source_release=len(catalog), historical_reserves_per_question=6, expert_model=EXPERT,
        expert_effort='medium', expert_endpoint='/responses', human_gold=False,
        construction='Independently replay original English first review with complete historical official reference. '
                     'Same production validator, one structural repair and RAG serializer. No current target data '
                     'or other author output in the expert request. Only error_found produces a case.',
        assignment='Fixed confirmation cohort. Only public question and problem-only frozen queries rank historical '
                   'problem statements. Unique historical families allocated round robin in cohort order. Select first '
                   'eligible case produced by both, report every skip and every uncovered target.',
        analysis='Primary: paired micro step F1, expert minus 120B. Secondary: each vs archived same-budget empty. '
                 'Report all 36 targets, paired gains/losses, family bootstrap interval and two-sided permutation. '
                 'A clear gain requires at least five F1 points and the lower 95% bound above zero. '
                 'Common-source case quality conditional on both authors publishing; no retrieval or population claim.'))


def verify():
    plan = read(OUT/'plan.json')
    current = {p.name:sha(p) for p in CODE}
    if current != plan['code']:
        bound = plan['code']
        for path in [OUT/'runtime_patch.json', *sorted((OUT/'runtime_patches').glob('*.json'))]:
            repair = read(path)
            require(repair['plan']==sha(OUT/'plan.json') and repair['before']==bound and
                    {k for k in bound if repair['after'][k]!=bound[k]} <= {Path(__file__).name, WORKER.name},
                    'Unrecorded implementation change')
            bound = repair['after']
        require(bound==current, 'Implementation does not match the recorded patches')
    require(plan['judge'] == t.judge.contract()
            and plan['public'] == sha(OUT/'public.json') and plan['routes'] == sha(OUT/'routes.json')
            and plan['allowlist']==sha(OUT/'author_allowlist.json')
            and all(sha(Path(k))==v for k,v in plan['inputs'].items()), 'Study inputs changed')
    return plan


def api_request(messages, cfg):
    require(messages[0]['role']=='system' and messages[-1]['role']=='user' and
            not t.p.SENSITIVE.search(t.wire.compact(messages)), 'Ineligible expert input')
    return dict(model=EXPERT, instructions=messages[0]['content'], input=messages[1:],
                reasoning=dict(effort=cfg['reasoning_effort']), max_output_tokens=cfg['max_tokens'],
                tools=[], store=False, stream=True)


def final_text(result):
    """Accept the provider's whitespace-only preamble without losing the original response."""
    substantive = []
    for item in result['output']:
        if item['type']=='reasoning':
            continue
        require(item['type']=='message' and item['role']=='assistant' and
                all(c['type']=='output_text' for c in item['content']), 'Invalid expert response type')
        text = ''.join(c['text'] for c in item['content']).strip()
        if text:
            require(item.get('phase') in (None,'final_answer'), 'Unexpected substantive expert preamble')
            substantive.append(text)
    require(len(substantive)==1, 'Expected a single substantive expert answer')
    return substantive[0]


def review_source(sid, row, cfg, taxonomy, ask):
    archive = read(SOURCE/'experiences'/(sid+'.json'))
    extraction.verify_review_delivery(SOURCE, row, archive)
    original = archive['value']['semantic_audit']
    require(original['status']=='error_found', 'Ordinary source did not produce a case')
    payload = dict(sample=row, taxonomy=taxonomy, max_rules_per_sample=cfg['max_rules_per_sample'])
    first = read(SOURCE/archive['evidence'][0]['file'])['request']
    messages = extraction.request_messages('extract_experience',payload,cfg)
    require(messages==first['messages'] and cfg['reasoning_effort']==first['reasoning_effort']=='medium'
            and cfg['max_tokens']==first['max_tokens'], 'Original production request does not replay')
    audit = None
    traces = []
    for attempt in range(2):
        body = api_request(messages,cfg)
        result = ask(body)
        if result.get('transport_status')=='no_terminal_response':
            require(result['request']==digest(body) and result['journal_sha256'],
                    'Unbound API transport failure')
            traces.append(dict(request=digest(body),transport_receipt=digest(result)))
            return dict(status='transport_incomplete',traces=traces)
        require(result['model']==EXPERT and result['reasoning']['effort']=='medium' and result.get('id'),
                'Wrong expert response identity')
        traces.append(dict(request=digest(body), response=digest(result), response_id=result['id']))
        if result['status']=='incomplete' and (result.get('incomplete_details') or {}).get('reason')=='max_output_tokens':
            return dict(status='output_limit',traces=traces)
        require(result['status']=='completed', 'Incomplete expert response')
        raw = final_text(result)
        if t.p.SENSITIVE.search(raw):
            return dict(status='ineligible_output', traces=traces)
        if raw.startswith('```json\n') and raw.endswith('```'):
            raw = raw[8:-3].strip()
        draft = {'_unparsed_response_text':raw}
        try:
            escaped, _ = extraction.old.escape_json_controls(raw)
            draft, _, _ = extraction.old.b.parse_json_escapes(escaped,repair=True)
            value = extraction.old.extraction.normalize_120b_experience(draft, **payload, legacy_symbolic=False)
            audit = extraction.review_fields.without_rule_metadata(value)['semantic_audit']
        except (ValueError, KeyError, TypeError) as exc:
            if attempt:
                return dict(status='invalid', validation_error=str(exc), traces=traces)
            messages = extraction.request_messages('repair_experience',
                dict(original=payload,draft=draft,validation_error=str(exc)),cfg)
        else:
            break
    entry = dict(status=audit['status'], traces=traces, production_receipt=archive['evidence'])
    if audit['status']=='error_found':
        def note(review):
            return en.QUESTION+row['question']+en.ANSWER+row['prediction']+'\n\nHistorical review\n'+json.dumps(review,ensure_ascii=False)
        entry['notes'] = {arm:note(v) for arm,v in zip(ARMS,(original,audit))}
        entry['expert_audit'] = audit
    return entry


def build(ask):
    routes = read(OUT/'routes.json')
    catalog = read(PARENT/'catalog.json')
    cases = {v['source_ids'][0]:v for v in read(SOURCE.parent/'libraries/cases.json')}
    rows = t.historical.corpus()
    cfg, taxonomy = read(SOURCE/'plan.json')['configuration'], read(SOURCE/'taxonomy.json')
    registry = t.audit.FamilyScreen(read(t.old.SOURCE/'inputs.json'))
    allowed = read(OUT/'author_allowlist.json')
    def match(sid):
        trace = []
        for candidate in routes[sid]:
            s = candidate['source']
            archive = SOURCE/'experiences'/(s+'.json')
            require(sha(archive)==catalog[s]['experience_sha256'], 'Changed historical experience')
            row = rows[s]
            visible = [row['question'],row['context'],row['prediction'],row['official_reference']]
            if s not in allowed or t.p.SENSITIVE.search(t.wire.compact(visible)):
                trace.append(dict(source=s,status='ineligible_input'))
                continue
            item = review_source(s,row,cfg,taxonomy,ask)
            if 'notes' in item:
                expected = cases[s]['text'].rsplit(en.REVIEW,1)
                require(len(expected)==2 and item['notes']['production']=='\n\nHistorical review\n'.join(expected),
                        'Ordinary case differs from frozen release')
                if any(t.p.SENSITIVE.search(note) or registry.matches(dict(id=s, question=note))
                       for note in item['notes'].values()):
                    item = dict(status='ineligible_material', traces=item['traces'])
            write(OUT/'sources'/(s+'.json'),item)
            trace.append(dict(source=s,status=item['status']))
            if item['status']=='error_found':
                return dict(source=s, history=trace, evidence=sha(OUT/'sources'/(s+'.json')))
        return dict(source=None,history=trace)
    with ThreadPoolExecutor(max_workers=3) as pool:
        matches = dict(zip(routes,pool.map(match,routes)))
    write(OUT/'pairs.json',matches)
    write(OUT/'retrieval.json',dict(direct=True, enrolled=len(matches),
          paired=sum(bool(p['source']) for p in matches.values()), assignments=sha(OUT/'pairs.json')))


def generate(ctx):
    public, matches = read(OUT/'public.json'), read(OUT/'pairs.json')
    previous = read(pilot.CAL/'publication.json')
    publication = {}
    for sid in read(OUT/'plan.json')['targets']:
        assignment = matches[sid]
        if assignment['source'] is None:
            continue
        path = OUT/'sources'/(assignment['source']+'.json')
        require(sha(path)==assignment['evidence'], 'Paired material changed')
        notes, row = read(path)['notes'], public[sid]
        base = previous[sid]['arms']['two_blind']
        groups = {}
        for arm in sorted(ARMS,key=lambda a:digest([sid,a])):
            require(isinstance(notes[arm],str) and notes[arm].strip(), 'Empty direct case')
            packet = dict(problem=row['question'], public_context=row['context'],
                numbered_student_solution=list(enumerate(row['prediction'].splitlines(),1)),
                previous_findings=row['earlier'],independent_checkpoints=row['checkpoints'],historical_notes=[notes[arm]])
            call=t.emit(OUT,'check',packet,t.method.CHECK,t.method.CHECK_SCHEMA,ctx)
            additions,rejected=t.method.publish(call['output'],row['prediction'])
            retained,trace=merge.select(OUT,row['question'],base,additions,ctx)
            groups[arm]=dict(source=assignment['source'],case_sha256=digest(notes[arm]),check=call['key'],
                             state=call['status'],rejected=rejected,merge=trace,diagnoses=base+retained)
        write(OUT/'questions'/(sid+'.json'),groups)
        publication[sid]=groups
    require(publication,'No pair received a case')
    write(OUT/'publication.json',publication)


def score(ctx):
    with patch.multiple(pilot,OUT=OUT,DEV=CONF,ARMS=ARMS):
        pilot.score(ctx)
    details=read(OUT/'details.json')
    archive=read(pilot.CAL/'details.json')['arms']
    ids=[r['id'] for r in details['expert']]
    def reference(arm):
        rows={r['id']:r for r in archive[arm]}
        return [rows[s] for s in ids]
    baseline=reference('empty')
    differences=[b['hits']-a['hits'] for a,b in zip(details['production'],details['expert'])]
    write(OUT/'paired.json',dict(primary=paired.paired_f1(details['production'],details['expert']),
        against_empty={a:paired.paired_f1(baseline,details[a]) for a in ARMS},
        archived={a:t.old.step.judge.match.summarize(reference(a)) for a in ('pure','empty')},
        root_count_by_question=dict(improved=sum(x>0 for x in differences),tied=differences.count(0),
                                    worsened=sum(x<0 for x in differences)),
        enrolled=len(read(OUT/'plan.json')['targets']), paired=len(ids), results=sha(OUT/'results.json')))
