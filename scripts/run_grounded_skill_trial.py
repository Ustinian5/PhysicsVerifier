"""Paired application of historical skills to local claims in frozen 30B answers."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rule_framework import flat_skill_rag, grounded_skill_check as method, step_match_lines
from scripts import run_gold_principle_trial as prior
from scripts import score_step_exam_reference as paired


read, sha, digest, freeze, require = prior.read, prior.sha, prior.digest, prior.freeze, prior.require
line, judge, runtime = prior.line, prior.judge, prior.study.merge.trial
SPEC_PATH = prior.SPEC.with_name('grounded_skill_trial.json')
SPEC = read(SPEC_PATH)
CODE = (*prior.CODE, SPEC_PATH, Path(__file__), Path(method.__file__), Path(flat_skill_rag.__file__))
PORT = SPEC['port']
URL = f'http://127.0.0.1:{PORT}/v1'
ARMS = SPEC['arms']
COMET = 'trainphysics_3441'
TWIN = COMET + '_consistent'


def anchor_rows(base):
    path = base/'step_pure/step_judge/publication.json'
    return {b['id']: b for b in read(path)['bindings']}


def anchor_record(base, binding):
    parts = Path(binding['path']).parts
    path = base.joinpath(*parts[parts.index('english_blind_verifier')+1:])
    require(sha(path) == binding['published_sha256'], 'Frozen direct diagnosis changed')
    return read(path)['diagnostics']


def select(base):
    skill_dir = base/'expert_skill_trial'
    require(sha(skill_dir/'banks.json') == SPEC['bank_sha256'], 'Historical skill bank changed')
    banks, routes = read(skill_dir/'banks.json'), read(skill_dir/'routes.json')
    subjects = SPEC['subjects_by_bank_id_prefix']
    require({k[:5] for k in banks} == set(subjects) and len(subjects) == len(banks), 'Topic control mismatch')
    history = {r['job']:r['source'] for r in routes.values()}
    docs = [dict(id=k, kind='skill', source_ids=[history[k]], **v['expert']['skills'][0]) for k,v in banks.items()]
    memory = flat_skill_rag.FlatMemory(docs)
    src = base.parent/'aligned_old99/evaluation/inputs.json'
    require(sha(src) == 'ebbbe347e2afe84fa9a8ae148fb1796979461e08363daf8eb5841f7e2926a327', 'Different frozen answers')
    allowed = set(anchor_rows(base))
    rows = {r['id']:r for r in read(src) if r['id'] in allowed and not prior.source.SENSITIVE.search(str(r))}
    require(set(SPEC['development_ids']) <= rows.keys(), 'Development paper missing')
    chosen = {s:dict(job=routes[s]['job'], source='registered development match') for s in SPEC['development_ids']}
    ranks = defaultdict(list)
    salt = SPEC['confirmation_salt']
    for sid, row in rows.items():
        if sid in routes:
            continue
        hits = memory.search(row['question'], 2)
        if not hits:
            continue
        top = hits[0]
        margin = round(top['score'] - (hits[1]['score'] if len(hits)>1 else 0), 6)
        ranks[top['id']].append((-margin, -top['score'], digest([salt, sid]), sid))
    candidates = sorted((i, *candidate, job) for job,bucket in ranks.items()
                        for i,candidate in enumerate(sorted(bucket)))
    confirmation = {}
    for _,neg_margin,neg_score,_,sid,job in candidates[:SPEC['confirmation_size']]:
        confirmation[sid] = dict(job=job, score=-neg_score, margin=-neg_margin, source='public question BM25')
    require(len(confirmation)==SPEC['confirmation_size'] and not set(confirmation)&routes.keys(), 'Confirmation overlaps earlier targets')
    order = sorted(confirmation,key=lambda s:digest([salt,'half',s]))
    for i,sid in enumerate(order):
        confirmation[sid]['half']=1+i//(len(order)//2)
    # Recheck the actual source packets against every target in the new cohort before publication.
    screen = prior.study.t.audit.FamilyScreen([rows[s] for s in [*chosen,*confirmation]])
    for sid in [*chosen,*confirmation]:
        require(all(m['heldout_id']==sid for m in screen.matches(rows[sid])), 'Repeated target family: '+sid)
    for doc in docs:
        packet=read(skill_dir/'writer_inputs'/(doc['id']+'.json'))
        require(digest(packet)==doc['id'], 'Different source input')
        submission=packet['historical_record']['historical_submission']
        entry=dict(id=doc['source_ids'][0], question=submission['question'], prediction=str(packet))
        require(not screen.matches(entry) and not prior.source.SENSITIVE.search(str(doc)), 'Source overlaps or is ineligible')
    return rows, memory.docs, chosen, confirmation


def setup(base, phase):
    rows, docs, dev, confirm = select(base)
    folder = base/'grounded_skill_trial'/phase
    routes = dict(dev if phase=='development' else confirm)
    bindings = anchor_rows(base)
    public = {s:dict(target=rows[s], anchor=anchor_record(base,bindings[s])) for s in routes}
    if phase=='development':
        before = base/'gold_principle_trial/kepler_execution_probe'
        require(read(before/'verification.json')['publication']==sha(before/'publication.json'), 'Unverified consistency control')
        twin=read(before/'public.json')['consistent']
        require(not public[COMET]['anchor'] and twin['question']==rows[COMET]['question'], 'Unmatched control paper')
        public[TWIN]=dict(target=dict(twin,id=TWIN),anchor=[])
        routes[TWIN]=dict(routes[COMET], edited_control=True)
    assignments={}
    for sid, route in routes.items():
        job=route['job']
        assignments[sid]=dict(route, topic=SPEC['subjects_by_bank_id_prefix'][job[:5]],
                              skill={k:docs[job][k] for k in ('title','text')},historical_source=docs[job]['source_ids'][0])
    freeze(folder/'public.json', public)
    freeze(folder/'assignments.json', assignments)
    code={p.name:sha(p) for p in CODE}
    previous=folder/'plan.json'
    if (previous.is_file() and sha(previous)=='f3941cc517a8df478f1e6a7b6830049e956f7c6dfe2931d92f09496d7e85b050'
            and (folder/'readout.json').is_file()):
        # The deployed checker used identical messages. Only original response key-order recovery changed.
        code[Path(__file__).name]=read(previous)['code'][Path(__file__).name]
    freeze(folder/'plan.json', dict(code=code, public=sha(folder/'public.json'),
           assignments=sha(folder/'assignments.json'), bank=SPEC['bank_sha256'], spec=sha(SPEC_PATH),
           original_publication=sha(base/'step_pure/step_judge/publication.json'),
           pure_config=sha(base/'step_pure/plan.json'), judge=line.contract(), phase=phase,
           retained=len(public), natural_ids=sorted(s for s in routes if s!=TWIN)))
    return folder


def infer(folder, path, messages, validator, config, ctx):
    cap=SPEC['max_output_tokens_per_call']
    limit=config['configuration']['limits']
    encoded=ctx.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,reasoning_effort='medium')
    require(len(ctx.tokenizer.encode(encoded,add_special_tokens=False))+cap<=limit['context_window'], 'Truncated local check')
    args=(path,messages,cap,validator,config)
    if ctx.client is None or (path/'result.json').is_file():
        response=judge.transport.saved_request(*args,available=limit['request_timeout_seconds'])
    else:
        response=judge.transport.request_once(folder,*args,ctx.tokenizer,ctx.client,available=limit['request_timeout_seconds'])
    raw=read(path/'raw.json')
    judge.transport.validate_effective_input(raw,ctx.tokenizer,config['configuration']['fixed_harmony_date'])
    actual=ctx.tokenizer.decode(raw['prompt_token_ids'],skip_special_tokens=False)
    prior.cross.en.verify_visible_users(actual,messages)
    require(messages[0]['content'] in actual, 'Different effective system prompt')
    if response['status']=='complete':
        original=validator(judge.base.r.parse_json(read(path/'response.json')['content']))
        require(original==response['value'], 'Parsed checker response differs from its publication')
        response=dict(response,value=original)
    return response


def inspect_case(item, *, folder, config):
    sid, arm, record, assigned = item
    ctx=SimpleNamespace(tokenizer=prior.tok,client=prior.client)
    packet=method.target(record['target'],record['anchor'])
    if arm!='empty':
        packet['historical_subject']=assigned['topic']
    if arm=='skill':
        packet['historical_skill']=assigned['skill']
    worker=folder/'checks'/sid/arm
    lines=record['target']['prediction'].splitlines()
    proposal=infer(folder,worker/'locate',method.messages(method.LOCATE,packet),partial(method.local_test,lines=lines),config,ctx)
    test=proposal['value'] if proposal['status']=='complete' else None
    calculated=[method.calculate(e) for e in test['calculations']] if test else []
    packet=dict(packet,proposed_test=test,calculator=calculated)
    decision=infer(folder,worker/'decide',method.messages(method.DECIDE,packet),method.verdict,config,ctx)
    result=decision['value'] or {}
    diagnosis=None
    if result.get('decision')=='contradiction' and test and test['student_quote']:
        diagnosis=dict(message=result['reason'],evidence=dict(quote=test['student_quote']),reference_ids=[])
    failed=proposal['status']!='complete' or decision['status']!='complete' or (result.get('decision')=='contradiction' and not diagnosis)
    return sid,arm,dict(failed=bool(failed), diagnosis=diagnosis, test=test, calculator=calculated,
                        decision=result, request_hashes=[sha(worker/s/'request.json') for s in ('locate','decide')],
                        raw_hashes=[sha(worker/s/'raw.json') for s in ('locate','decide')])


def decide_one(job, *, shared, cfg, port):
    k,(row,messages)=job
    with patch.object(line,'PORT',port):
        response=line.request(shared,k,row,messages,cfg,f'http://127.0.0.1:{port}/v1',prior.client,prior.tok)
    require(response is not None,'Missing independent decision')
    if response['status']=='complete':
        return k,response['value']
    require(response['status']=='content_failure','Invalid judge transport')
    return k,dict(location_status='content_failure',span=None,effective_decision=dict(disposition='unclear',
                  root_ids=[],source_quote='',rationale='No usable single-pass judgment.'))


def assess(folder, base, plan, public, additions, pool, port):
    ids=plan['natural_ids']
    bench={r['id']:r for r in prior.cross.benchmark()}
    rows=[bench[s] for s in ids]
    orig=base/'step_judge_lines/pure'
    saved=read(orig/'decisions.json')
    original_details={r['id']:r for r in read(orig/'details.json')['pure']}
    bound={r['id']:r for r in read(orig/'publication.json')['bindings']}
    groups=['anchor',*ARMS]
    combined={}
    for row in rows:
        sid=row['id']
        anchor=public[sid]['anchor']
        keys=[digest([sid,step_match_lines.messages(row,d)]) for d in anchor]
        require(keys==bound[sid]['keys'], 'Frozen diagnostic identities changed')
        for arm in groups:
            diagnoses=list(anchor)
            d=None if arm=='anchor' else additions[sid][arm]['diagnosis']
            if d and digest([sid,step_match_lines.messages(row,d)]) not in keys:
                diagnoses.append(d)
            record=dict(failed=False,status='preserved_anchor',diagnostics=diagnoses)
            combined[sid,arm]=dict(record,sha256=digest(record))
    coverage=dict(evaluated_questions=len(ids),evaluated_active_roots=sum(len(r['gt']) for r in rows))
    data=(rows,combined,coverage,dict(arms=groups,publication=sha(folder/'publication.json'),trial=sha(folder/'plan.json')))
    shared=folder/'blind_judge'
    scoring=folder/'scoring'
    cfg,release,jobs=line.bind(scoring,data,shared)
    require(cfg==plan['judge'], 'Blind judge changed')
    fresh=[(k,v) for k,v in jobs.items() if k not in saved]
    decisions={k:saved[k] for k in jobs if k in saved}
    decisions.update(pool.map(partial(decide_one,shared=shared,cfg=cfg,port=port),fresh))
    freeze(scoring/'decisions.json',decisions)
    details={a:[] for a in groups}
    first={a:[] for a in groups}
    for binding in release['bindings']:
        sid,arm=binding['id'],binding['arm']
        judged=[decisions[k] for k in binding['keys']]
        first[arm].extend(judged)
        r=line.reuse.location.score_row(bench[sid],combined[sid,arm],[v['effective_decision'] for v in judged],[v['span'] for v in judged])
        details[arm].append(r)
        if arm=='anchor':
            require(all(r[k]==original_details[sid][k] for k in ('gt','locatable','published','hits','matches')), 'Baseline score differs')
    freeze(scoring/'details.json',details)
    assignments=read(folder/'assignments.json')
    subsets={'all':set(ids)}
    if plan['phase']=='confirmation':
        subsets.update({f'half{n}':{s for s in ids if assignments[s]['half']==n} for n in (1,2)})
    report={}
    for name,subset in subsets.items():
        selected={a:[r for r in v if r['id'] in subset] for a,v in details.items()}
        roots={a:{m['root_id'] for r in v for m in r['matches']} for a,v in selected.items()}
        report[name]=dict(metrics={a:judge.match.summarize(v) for a,v in selected.items()},
                          gains={a:sorted(v-roots['anchor']) for a,v in roots.items()},
                          losses={a:sorted(roots['anchor']-v) for a,v in roots.items()},
                          skill_minus={a:paired.paired_f1(selected[a],selected['skill']) for a in ('empty','topic')})
    count={a:line.counts(v) for a,v in first.items()}
    stable=plan['phase']=='confirmation' and all(
        report['all']['skill_minus'][a]['delta_f1_pp']>=3 and report['all']['skill_minus'][a]['paired_bootstrap_ci95_pp'][0]>0
        and all(report['half'+str(i)]['skill_minus'][a]['delta_f1_pp']>0 for i in (1,2)) for a in ('empty','topic'))
    passed=all(not report['all']['losses'][a] and count[a]['total'] and count[a]['technical_failure_rate']<=.05 for a in ARMS)
    if plan.get('require_extra_hits'):
        totals=report['all']['metrics']
        stable=stable and all(totals['skill']['hits']>totals[a]['hits'] for a in ('empty','topic'))
    freeze(folder/'readout.json',dict(subsets=report,first_pass=count,stable=bool(stable and passed),
            acceptance=bool(passed),new_judge_requests=len(fresh),physical_reference_is_human=False,
            local_failures={a:sum(bool(additions[s][a]['failed']) for s in ids) for a in ARMS}))


def run(base, phase, online, *, prepare_trial=setup, checker=inspect_case, files=CODE, port=PORT, cards=(7,6,5,4)):
    folder=prepare_trial(base,phase)
    plan=read(folder/'plan.json')
    public=read(folder/'public.json')
    assignments=read(folder/'assignments.json')
    cfg=read(base/'step_pure/plan.json')['configuration']
    cfg=dict(cfg,model=cfg['model']['model'],api_base=f'http://127.0.0.1:{port}/v1')
    config=dict(configuration=cfg,configuration_sha256=digest(cfg))
    jobs=[(s,a,public[s],assignments[s]) for s in public for a in ARMS]
    jobs.sort(key=lambda j:digest(['grounded-local',j[0],j[1]]))
    def measure():
        pub={s:{} for s in public}
        # The frozen transport uses SIGALRM for per-request deadlines.
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),
                                 initializer=prior.initialize,initargs=(online,)) as pool:
            work=partial(checker, folder=folder,config=config)
            for i,(sid,arm,result) in enumerate(pool.map(work,jobs),1):
                pub[sid][arm]=result
                print(phase,'local checks',i,'/',len(jobs),flush=True)
            freeze(folder/'publication.json',pub)
            assess(folder,base,plan,public,pub,pool,port)
    if online:
        with patch.object(runtime,'TRIAL_FILES',files), runtime.runtime(folder,cards,port) as (_,start):
            if not (folder/'readout.json').exists():
                start()
                measure()
    else:
        measure()
        path=max(folder.glob('service_run_*/release.json'),key=lambda p:int(p.parent.name.split('_')[-1]))
        release=read(path)
        require(release['gauges'] and not any(release['gauges'].values()) and not release['owned_gpu_pids']
                and not release['session_workers'] and not release['port_listeners'], 'Service was not released')
        freeze(folder/'verification.json',dict(offline_replay=True,node='node14',gpu=read(path.parent/'deployment.json')['gpu_index'],
            released_unix=release['unix'],release=sha(path),publication=sha(folder/'publication.json'),
            readout=sha(folder/'readout.json'),assignments=sha(folder/'assignments.json'),plan=sha(folder/'plan.json')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','confirm','run','verify'))
    cli.add_argument('phase',choices=('development','confirmation'))
    cli.add_argument('--base',type=Path,default=prior.OUT.parent)
    args=cli.parse_args()
    if args.action=='prepare':
        dest=setup(args.base,args.phase)
        print(dest,read(dest/'plan.json')['natural_ids'])
    elif args.action=='confirm':
        dest=args.base/'grounded_skill_trial'/args.phase
        prior.study.t.p.final.confirm(dest,sha(dest/'plan.json'))
    else:
        run(args.base,args.phase,args.action=='run')
