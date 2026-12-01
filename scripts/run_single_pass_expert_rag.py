"""A single blind step CHECK per arm with a source-matched, sealed historical audit."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

from rule_framework import verifier_english as en
from scripts import run_verified_case_delivery as old
from scripts import run_small_rag_study as study
from scripts import score_step_exam_reference as paired
from scripts import author_single_pass_rag as author

line = study.t.judge
judge = line.judge
read, sha, digest, require, freeze = old.read, old.sha, old.digest, old.require, old.freeze
OUT = author.MASTER
PURE = line.WORK/'step_pure'
ARMS = ('pure','production','expert')
CODE = (Path(__file__),Path(author.__file__),Path(en.__file__),Path(line.__file__),Path(paired.__file__))
PORT = line.PORT


def archived_authors(reserves=False):
    """Bind each source-only historical record to its real, independently archived model input and output."""
    source_map = read(OUT/('mechanism_reserves.json' if reserves else 'mechanism_screen.json'))['rows']
    ids = {x['source'] for r in source_map for x in r['candidates']}
    small = study.OUT
    paired_source = study.prior.OUT
    construction = study.prior.SOURCE
    catalog = read(study.prior.PARENT/'catalog.json')
    cfg, taxonomy = read(construction/'plan.json')['configuration'], read(construction/'taxonomy.json')
    corpus = study.t.historical.corpus()
    exchange = study.transport.bridge.Exchange(paired_source/'node13_handoff',1)
    reqdir = study.transport.bridge.REQUESTS.with_name('expert_rag_paired')
    repdir = study.transport.bridge.RESPONSES.with_name('expert_rag_paired')
    cases, firsts = {}, {}
    for sid in sorted(ids):
        row=corpus[sid]
        _, messages, receipt=study.historical_request(row,cfg,taxonomy)
        body=study.prior.api_request(messages,cfg)
        key=digest(body)
        source_path=construction/'experiences'/(sid+'.json')
        require(sha(source_path)==catalog[sid]['experience_sha256'] and
                receipt['value']['semantic_audit']['status']=='error_found','Source outside published error cases')
        firsts[sid]=dict(key=key,receipt=sha(source_path))
        freeze(OUT/'historical_inputs'/(sid+'.json'),body)
        expert=origin=None
        smallrec=small/'reviews/expert'/(sid+'.json')
        previous=paired_source/'sources'/(sid+'.json')
        if smallrec.exists():
            item=read(smallrec)
            require(item['first_request']==key and read(small/'first_requests'/(sid+'.json'))==body,'Wrong small review')
            audit=item['audit'];traces=item['traces']
            for tr in traces:
                trace=small/'expert_api'/tr['request'];raw=read(trace/'response.json')
                require(digest(read(trace/'request.json'))==tr['request'] and digest(raw)==tr['response'] and
                        raw['model']==author.EXPERT,'Invalid historical small review')
            if audit:
                expert=old.visible_review(audit);origin=dict(kind='archived_astra',trace=traces)
                verified=read(old.SPEC)['sources'].get(sid)
                if verified and verified.get('amendment'):
                    require(verified['expert_review_sha256']==digest(audit),'Changed earlier expert draft')
                    expert=verified['amendment'];origin['sealed_amendment']=digest(expert)
        if expert is None and previous.exists():
            item=read(previous);traces=item['traces']
            if item.get('expert_audit') is not None:
                require(traces[0]['request']==key and exchange.get(reqdir/f'author-{key}.bin')==body,
                        'Different construction-only author input')
                for tr in traces:
                    name='author-'+tr['request']+'.bin';res=exchange.get(repdir/name)
                    require(digest(exchange.get(reqdir/name))==tr['request'] and digest(res)==tr['response'] and
                            res['model']==author.EXPERT and res['reasoning']['effort']=='medium','Expert identity drift')
                expert=old.visible_review(item['expert_audit']);origin=dict(kind='archived_astra',trace=traces)
        if expert is not None:
            cases[sid]=dict(review=expert,origin=origin,first_request=key)
    suffix='_reserves' if reserves else ''
    freeze(OUT/f'historical_request_keys{suffix}.json',firsts)
    freeze(OUT/f'archived_source_reviews{suffix}.json',cases)


def combined(stem):
    primary=read(OUT/(stem+'.json'))
    extra=read(OUT/(stem+'_reserves.json'))
    require(not set(primary).intersection(extra),'Reserve sources already reviewed')
    return {**primary,**extra}


def final_audit(sid, archives):
    file=OUT/'author_reviews'/(sid+'.json')
    if file.is_file():
        audit=read(file)
        require(audit['first_request']==combined('historical_request_keys')[sid]['key'] and
                audit['source']==sid and audit['model']==author.EXPERT,'Unbound historical expert result')
        return audit['review'], dict(kind=audit.get('author_route','astra_api'),evidence=sha(file))
    previous=archives[sid]
    return previous['review'],previous['origin']


def public_row(r):
    return {k:r[k] for k in ('id','question','prediction','context')}


def prepare():
    screen_file=OUT/'mechanism_screen.json'
    assignments=read(OUT/'eligible_pairs.json')
    require(sha(screen_file)==assignments['screen_sha256'],'Physical pairing changed')
    by_target={r['target']:r['candidates'] for r in read(screen_file)['rows']}
    reserve_file=OUT/'mechanism_reserves.json'
    reserves=read(reserve_file)
    require(reserves['initial_screen_sha256']==sha(screen_file) and assignments['reserves_sha256']==sha(reserve_file), 'Reserve registration changed')
    for row in reserves['rows']:
        by_target[row['target']].extend(row['candidates'])
    archives=combined('archived_source_reviews'); corpus=study.t.historical.corpus()
    cat=read(study.prior.PARENT/'catalog.json'); check_scope=study.get_screens()
    original=read(PURE/'plan.json');cfg=original['configuration']
    require(digest(cfg)==original['configuration_sha256'] and cfg['pure_prompt']==en.STEP_DIRECT,'Pure prompt changed')
    rows,cov=judge.benchmark(Path(cfg['step_benchmark']));targets={r['id']:r for r in rows}
    screen = study.t.audit.FamilyScreen([public_row(r) for r in rows]);public={};banks={};pairs={};origins={}
    # The target family registry also covers bench questions outside the previous splits.
    edges={r['id']:{m['heldout_id'] for m in screen.matches(public_row(r))} for r in rows}
    seen=set(); families={}
    for sid in edges:
        if sid in seen:continue
        component={sid};pending=[sid]
        while pending:
            here=pending.pop();new=(edges[here]|{x for x in edges if here in edges[x]})-component
            component.update(new);pending.extend(new)
        seen.update(component);families.update(dict.fromkeys(component,digest(sorted(component))))
    used=set()
    for registered in read(study.t.OUT/'cohorts.json')['splits'].values():
        require(all(families[r['id']]==r['family'] for r in registered),'Step-family registry drift')
    for pair in assignments['pairs']:
        sid,src=pair['target'],pair['source'];raw=corpus[src];row=targets[sid]
        require(len(public)<20 and sid not in public and src not in banks and src in cat and
                pair['root'] in {e['root_id'] for e in row['roots']} and
                any(x['root']==pair['root'] and x['source']==src for x in by_target[sid]),'Invalid match')
        family=families[sid];hf=cat[src]['family'];require(family not in used and hf not in used,'Repeated family')
        used.update([family,hf]); review,origin=final_audit(src,archives)
        historic=read(study.prior.SOURCE/'experiences'/(src+'.json'))['value']['semantic_audit']
        require(historic['status']==review['status']=='error_found' and review['key_errors'],'Expected two real audits')
        require(pair['expert_quote'] in json.dumps(review,ensure_ascii=False) or
                any(pair['expert_quote'] in str(v) for e in review['key_errors'] for v in e.values()) or
                pair['expert_quote'] in review['summary'],'Gold mechanism not present in the sealed record')
        case={}
        for arm,audit in [('expert',review),('production',old.visible_review(historic))]:
            a=old.visible_review(audit)
            packet=dict(question=raw['question'],original_student_solution=raw['prediction'],historical_review=a)
            text=json.dumps(packet,ensure_ascii=False)
            require(not study.t.p.SENSITIVE.search(text) and
                    not study.screen(check_scope,src,dict(id=src,question='',context='',answer='',prediction=text),
                                     json.dumps(a,ensure_ascii=False)), 'Historical isolation failed: '+src)
            case[arm]=packet
        require(not study.t.p.SENSITIVE.search(json.dumps(public_row(row),ensure_ascii=False)),'Excluded target')
        banks[src]=case;public[sid]=public_row(row);pairs[sid]=dict(source=src,root=pair['root'],target_family=family,
                                                                     source_family=hf);origins[src]=origin
    require(bool(public),'No verified pairs')
    for name,data in [('public',public),('banks',banks),('pairs',pairs),('origins',origins)]:freeze(OUT/(name+'.json'),data)
    paths=[screen_file,reserve_file,OUT/'historical_request_keys_reserves.json',OUT/'archived_source_reviews_reserves.json',OUT/'eligible_pairs.json',OUT/'archived_source_reviews.json',OUT/'historical_request_keys.json',
           PURE/'plan.json',*(OUT/(name+'.json') for name in ('public','banks','pairs','origins'))]
    require(assignments['counts']['eligible_pairs']==len(pairs) and len(set(pairs))==len(pairs),
            'Pair accounting differs from the frozen assignment')
    for src in origins:
        item=OUT/'author_reviews'/(src+'.json')
        if item.is_file():paths.append(item)
    freeze(OUT/'plan.json',dict(code={p.name:sha(p) for p in CODE},public=sha(OUT/'public.json'),
         files={str(p):sha(p) for p in paths},judge=line.contract(),targets=list(public),arms=ARMS_LIST,
         order=[p['target'] for p in assignments['pairs']],source_coverage=assignments['counts'],
         max_tokens=cfg['limits']['max_tokens_per_response'],date=cfg['fixed_harmony_date'],human_gold=False))


ARMS_LIST=list(ARMS)


def messages(row, case=None):
    msgs=en.direct_messages(row,en.STEP_DIRECT)
    if case is not None:
        data=json.loads(msgs[1]['content']);data['historical_case_from_a_different_problem']=case
        msgs[1]['content']=json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|')
    return msgs


def verify():
    plan=read(OUT/'plan.json')
    require(plan['code']=={p.name:sha(p) for p in CODE} and plan['judge']==line.contract() and
            all(sha(Path(k))==v for k,v in plan['files'].items()),'Frozen trial changed')
    return plan


def validate(v):
    return judge.base.r.validate_diagnostics(v)


def baseline(row, reference, tokenizer):
    folder=judge.base.path_for(PURE,'formal','pure',row).parent/'turn_01'
    req=read(folder/'request.json');body=req['request'];raw=read(folder/'response.sse');reply=read(folder/'response.json')
    pure=messages(row)
    wanted=dict(model=reference['model']['model'],temperature=0,top_p=1,max_tokens=reference['limits']['max_tokens_per_response'],
                stream=False,return_token_ids=True,reasoning_effort='medium',messages=pure)
    require(body==wanted and raw['model']==body['model'] and req['request_sha256']==judge.base.r.sha256_value(body)
            and reply['raw_sse_sha256']==sha(folder/'response.sse'),'Original first response cannot be reused')
    judge.transport.validate_effective_input(raw,tokenizer,reference['fixed_harmony_date'])
    en.verify_visible_users(tokenizer.decode(raw['prompt_token_ids'],skip_special_tokens=False),pure)
    failed=bool(reply.get('error'));reason=reply.get('error');diagnoses=[]
    if not failed:
        try:
            diagnoses=validate(judge.base.r.parse_json(reply['content']))
        except (ValueError,TypeError,KeyError) as exc:
            failed=True;reason=str(exc)
    return dict(diagnostics=diagnoses,failed=failed,reason=reason,state='content_failure' if failed else 'complete',
                source=str(folder),raw_sha256=sha(folder/'response.sse'),request=sha(folder/'request.json'),
                historical_repair_omitted=(folder.parent/'turn_02/request.json').exists()),body


def generate(plan,ctx):
    public,banks,pairs=[read(OUT/(x+'.json')) for x in ('public','banks','pairs')]
    cfg=read(PURE/'plan.json')['configuration'];c=dict(cfg,model=cfg['model']['model'],api_base=f'http://127.0.0.1:{PORT}/v1')
    opts=dict(configuration=c,configuration_sha256=digest(c));rec={}; jobs=[]
    for sid in plan['order']:
        pure,body=baseline(public[sid],cfg,ctx.tokenizer);rec[sid]={'pure':pure}
        for arm in sorted(ARMS[1:],key=lambda a:digest([sid,a])):
            jobs.append((sid,arm,body))
    def check(job):
        sid,arm,baseline_body=job
        case=banks[pairs[sid]['source']][arm]; expected=messages(public[sid],case)
        folder=OUT/'checks'/arm/sid
        args=(folder,expected,plan['max_tokens'],validate,opts)
        if (folder/'result.json').is_file():
            item=judge.transport.saved_request(*args,available=c['limits']['request_timeout_seconds'])
        else:
            require(ctx.client is not None,'Missing first response during offline replay')
            item=judge.transport.request_once(OUT,*args,ctx.tokenizer,ctx.client,available=c['limits']['request_timeout_seconds'])
        sent=read(folder/'request.json')['request'];require(sent==dict(baseline_body,messages=expected),'Arm parameters differ')
        payload=json.loads(sent['messages'][1]['content']);require(payload.pop('historical_case_from_a_different_problem')==case
               and payload==json.loads(baseline_body['messages'][1]['content']), 'Historical material or blind target changed')
        return sid,arm,dict(diagnostics=item['value'] or [],failed=item['status']!='complete',state=item['status'],
                            reason=item['reason'],request=sha(folder/'request.json'),raw_sha256=sha(folder/'raw.json'))
    # The shared transport enforces each absolute deadline with a main-thread SIGALRM.
    for job in jobs:
        sid, arm, value = check(job)
        rec[sid][arm] = value
    freeze(OUT/'publication.json',rec)


def score(plan,ctx):
    public=read(OUT/'public.json'); released=read(OUT/'publication.json');pairs=read(OUT/'pairs.json')
    cfg=read(PURE/'plan.json')['configuration']; original, _=judge.benchmark(Path(cfg['step_benchmark']))
    selected={r['id']:r for r in original if r['id'] in public}; ordered=[selected[s] for s in plan['order']]
    checks={}
    for sid,arms in released.items():
        for arm,entry in arms.items():
            checks[sid,arm]=dict(diagnostics=entry['diagnostics'],status=entry['state'],failed=entry['failed'],
                                 sha256=digest(entry))
    data=(ordered,checks,dict(evaluated_questions=len(ordered),evaluated_active_roots=sum(len(r['gt']) for r in ordered)),
          dict(arms=ARMS_LIST,trial=sha(OUT/'plan.json'),publication=sha(OUT/'publication.json')))
    folder=OUT/'blind_judge'; report=OUT/'scoring';contract,_,jobs=line.bind(report,data,folder)
    def decide(job):
        key,(row,msg)=job;dest=folder/'judgments'/key
        older=line.ROOT/'judgments'/key
        if not dest.exists() and (older/'result.json').exists():
            dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(older,target_is_directory=True)
        require(line.request(folder,key,row,msg,contract,f'http://127.0.0.1:{PORT}/v1',ctx.client,ctx.tokenizer)
                is not None,'Missing judge response')
    for job in jobs.items():
        decide(job)
    outcome=line.evaluate(report,data,folder);details=read(report/'details.json');stats={}
    for arm in ARMS:
        vals=details[arm];met=outcome['provisional_scores'][arm];n=sum(x['published'] for x in vals)
        hits=sum(x['hits'] for x in vals); den=sum(x['gt'] for x in vals)
        pre=hits/n if n else 0; recall=hits/den; full=2*hits/(n+den)
        labelled={x['id']:any(m['root_id']==x['id']+'/'+pairs[x['id']]['root'] for m in x['matches']) for x in vals}
        stats[arm]=dict(score=met,all_published=dict(precision=pre,recall=recall,f1=full),designated=labelled,
                        technical=outcome['first_pass'][arm],failed_checks=sum(x['failed'] for x in vals))
    compare={}
    for new,oldarm in [('expert','pure'),('expert','production'),('production','pure')]:
        a=stats[new]['designated'];b=stats[oldarm]['designated']
        hits=lambda group:{(v['id'],m['root_id']) for v in details[group] for m in v['matches']}
        left,right=hits(oldarm),hits(new)
        compare[new+'_vs_'+oldarm]=dict(paired.paired_f1(details[oldarm],details[new]),
                gained=[k for k in a if a[k] and not b[k]],lost=[k for k in a if b[k] and not a[k]],
                all_gained=sorted([list(v) for v in right-left]),all_lost=sorted([list(v) for v in left-right]))
    freeze(OUT/'readout.json',dict(n=len(ordered),roots=data[2]['evaluated_active_roots'],metrics=stats,contrasts=compare,
        source_coverage=plan['source_coverage'],pure_from_first_responses=len(ordered),
        archived_second_turns_omitted=sum(group['pure']['historical_repair_omitted'] for group in released.values()),
        new_checks=len(ordered)*2,judge_unique=len(jobs),judge_reused=sum((folder/'judgments'/k).is_symlink() for k in jobs)))


def run(offline):
    from transformers import AutoTokenizer
    plan=verify()
    with ExitStack() as stack:
        if offline:
            ctx=SimpleNamespace(client=None,tokenizer=AutoTokenizer.from_pretrained(study.t.node.host.HOT/'models/gpt-oss-120b',local_files_only=True))
        else:
            stack.enter_context(patch.object(study.merge.trial,'TRIAL_FILES',CODE))
            ctx,start=stack.enter_context(study.merge.trial.runtime(OUT,(7,6,5,4),PORT))
            if not (OUT/'readout.json').is_file():
                start()
        generate(plan,ctx)
        score(plan,ctx)
    if offline:
        release_files=list(OUT.glob('service_run_*/release.json'))
        require(release_files,'Missing release receipt')
        latest=max(release_files,key=lambda f:int(f.parent.name.rsplit('_',1)[1]))
        release=read(latest)
        require(release['gauges'] and not any(release['gauges'].values()) and not release['owned_gpu_pids']
                and not release['session_workers'] and not release['port_listeners'],'GPU release incomplete')
        freeze(OUT/'verification.json',dict(plan=sha(OUT/'plan.json'),readout=sha(OUT/'readout.json'),
                publication=sha(OUT/'publication.json'),release=sha(latest),released_unix=release['unix'],
                gpu=read(latest.parent/'deployment.json')['gpu_index'],node='node14',offline_replay=True))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('archive','archive-reserves','prepare','run','confirm','verify'))
    args=cli.parse_args();study.t.node.node()
    if args.action in ('archive','archive-reserves'):archived_authors(args.action=='archive-reserves')
    elif args.action=='prepare':prepare()
    elif args.action=='confirm':study.t.p.final.confirm(OUT,sha(OUT/'plan.json'))
    else:run(args.action=='verify')

if __name__=='__main__':main()
